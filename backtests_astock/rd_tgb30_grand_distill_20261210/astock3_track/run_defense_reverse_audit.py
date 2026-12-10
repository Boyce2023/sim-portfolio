#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 3A: Quantitative PIT reverse-audit of Defense KOLs' bearish/avoid crash-catching features."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_MD = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock3_track/defense_kol_reverse_audit.md"
OUTCOMES = SIM / "backtests_astock/taoguba_kol_v1_accuracy_audit_20261210/tgb_kol_v1_pit_outcomes.csv"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
DEF_KOLS = ["主升龙头空空龙", "南山游龙", "候猎寻龙", "96阿明", "庄哥说股", "延边刺客", "作手阿意"]
FEAT_COLS = [
    "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
    "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
    "streak", "zt_cnt_20d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct",
    "rz_amt_share", "zdjk_active", "reg_risk_10d", "tox_90d", "is_zt", "is_yizi", "is_dt",
]


def main() -> int:
    oc = pd.read_csv(OUTCOMES)
    oc["code6"] = oc["code6"].astype(str).str.zfill(6)
    oc["buy_date"] = oc["buy_date"].astype(str).str[:10]
    cols = ["date", "code6", "name", "turn_20d_mean", "amt_20d_mean"] + FEAT_COLS
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc[sfc["date"] >= "2025-01-01"].sort_values(["code6", "date"]).reset_index(drop=True)
    # Map each buy_date to strictly prior trading date (T-1)
    tdates = sorted(sfc["date"].unique())
    prev_map = {tdates[i]: tdates[i - 1] for i in range(1, len(tdates))}
    oc["t1_date"] = oc["buy_date"].map(prev_map)
    sfc["vol_ratio_20"] = sfc["amt_yi"] / sfc["amt_20d_mean"].replace(0, np.nan)
    sfc["turn_ratio_20"] = sfc["turn_pct"] / sfc["turn_20d_mean"].replace(0, np.nan)
    sfc["upper_wick_proxy"] = sfc["ret"] - sfc["intraday_ret"]
    m = oc.merge(sfc, left_on=["t1_date", "code6"], right_on=["date", "code6"], how="inner")

    bear_def = m[m["kol"].isin(DEF_KOLS) & m["stance"].isin(["bearish_avoid", "sold_exit"])]
    bear_all = m[m["stance"].isin(["bearish_avoid", "sold_exit"])]
    bull_all = m[m["stance"].isin(["bullish_buy", "conditional_watch"])]
    hit_def = bear_def[bear_def["d0_ret%"] <= -4.0]
    miss_def = bear_def[bear_def["d0_ret%"] > 0.0]

    md = [
        "# 防守专才看空避坑 PIT（点时点）微观特征定量逆向报告\n",
        f"- 覆盖防守与高避坑专才：`{', '.join(DEF_KOLS)}`",
        f"- 匹配到 T-1 SFC 特征样本：专才看空/清仓共 `{len(bear_def)}` 笔（其中次日真大跌 `d0_ret<=-4%` 命中 `{len(hit_def)}` 笔，命中率 `{len(hit_def)/max(1,len(bear_def))*100:.1f}%`，均值 `d0_ret={bear_def['d0_ret%'].mean():.2f}%`，`r_t1={bear_def['r_t1%'].mean():.2f}%`）；全 30 人看空共 `{len(bear_all)}` 笔；全 30 人看多对照 `{len(bull_all)}` 笔。\n",
        "## 一、逐人看空避坑精准度与 T-1 特征画像\n",
        "| 游资 | 看空/清仓笔数 | 次日大跌<=-4%占比 | 均值 d0_ret% | 均值 r_t1% | T-1 均连板 | T-1 均换手% | T-1 均 5日涨幅% | T-1 均量比20d | T-1 炸板占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in DEF_KOLS:
        g = bear_def[bear_def["kol"] == k]
        if not len(g): continue
        md.append(f"| {k} | {len(g)} | {(g['d0_ret%']<=-4).mean()*100:.1f}% | {g['d0_ret%'].mean():+.2f}% | {g['r_t1%'].mean():+.2f}% | {g['streak'].mean():.2f} | {g['turn_pct'].mean():.1f}% | {g['ret_5d'].mean()*100:+.1f}% | {g['vol_ratio_20'].median():.2f}x | {(g['reopen_cnt']>0).mean()*100:.1f}% |")

    md.append("\n## 二、精准抓大跌（`d0_ret<=-4%`）vs 看空踏空（`d0_ret>0%`）vs 全场看多对照（按效应差排序）\n")
    md.append("| T-1 PIT 特征 | 专才准抓大跌中位 | 专才看空均值 | 全场看多均值 | 专才准大跌 vs 踏空差值 | 可量化避坑假设 |")
    md.append("|---|---:|---:|---:|---:|---|")
    check_cols = ["streak", "turn_pct", "turn_ratio_20", "vol_ratio_20", "ret", "intraday_ret", "ret_5d", "ret_10d", "ret_20d", "dist_ma5", "dist_ma20", "dd_from_20d_high", "reopen_cnt", "first_seal_hhmm", "seal_ratio", "lhb_lasa_buy_pct", "lhb_quant_net_yi", "lhb_inst_net_yi", "rz_amt_share", "zdjk_active", "reg_risk_10d", "zt_cnt_20d", "amt_yi", "op_ret%"]
    rows = []
    for c in check_cols:
        if c not in m.columns: continue
        a, b, d, u = hit_def[c].astype(float), miss_def[c].astype(float), bear_def[c].astype(float), bull_all[c].astype(float)
        diff = a.mean() - b.mean()
        sd = max(1e-6, float(d.std()))
        z = diff / sd
        rows.append((abs(z), c, a.median(), d.mean(), u.mean(), diff, z))
    for _, c, med, dm, um, diff, z in sorted(rows, reverse=True):
        hint = "高位显著偏高->反向VETO" if diff > 0 else "高位显著偏低->反向VETO"
        md.append(f"| `{c}` | {med:.3f} | {dm:.3f} | {um:.3f} | {diff:+.3f} (z={z:+.2f}) | {hint} |")

    md.append("\n## 三、单因子阈值组合在专才看空池里的真大跌命中率（直接供 Stage 2 F016+ 筛选）\n")
    conds = [
        ("T-1 炸板(reopen>=1)且高换手(turn>=20%)", (m["reopen_cnt"] >= 1) & (m["turn_pct"] >= 20)),
        ("T-1 5日暴涨>=35%且偏离MA5>=12%(极度加速)", (m["ret_5d"] >= 0.35) & (m["dist_ma5"] >= 0.12)),
        ("T-1 巨量滞涨(量比>=3x且非涨停)", (m["vol_ratio_20"] >= 3.0) & (~m["is_zt"].fillna(False))),
        ("T-1 拉萨散户席位占比>=15%且连板>=2", (m["lhb_lasa_buy_pct"] >= 15.0) & (m["streak"] >= 2)),
        ("T-1 量化净卖出(lhb_quant<-0.3亿)或散户接盘", (m["lhb_quant_net_yi"] <= -0.3) | (m["lhb_lasa_buy_pct"] >= 20.0)),
        ("T-1 融资买入占比飙高(rz_amt_share>=12%)且高连板", (m["rz_amt_share"] >= 0.12) & (m["streak"] >= 2)),
        ("T-1 高位严重回撤(dd_from_20d_high<=-8%且ret_20d>=30%)", (m["dd_from_20d_high"] <= -0.08) & (m["ret_20d"] >= 0.30)),
        ("今早低开<-3%叠昨高换手>=20%(负反馈兑现)", (m["op_ret%"] <= -3.0) & (m["turn_pct"] >= 20)),
    ]
    for lbl, mask in conds:
        sub = m[mask]
        if len(sub) < 10: continue
        md.append(f"- **{lbl}**：全样本 `N={len(sub)}`，均 `d0_ret={sub['d0_ret%'].mean():+.2f}%`，均 `r_t1={sub['r_t1%'].mean():+.2f}%`，大跌(`<=-4%`)率 `{(sub['d0_ret%']<=-4).mean()*100:.1f}%`")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[STAGE3A DONE] wrote {OUT_MD} | def_bear={len(bear_def)} hit_crash={len(hit_def)} ({len(hit_def)/max(1,len(bear_def))*100:.1f}%)")
    for _, c, med, dm, um, diff, z in sorted(rows, reverse=True)[:10]:
        print(f"  TOP_DIFF {c}: hit_med={med:.3f} bear_avg={dm:.3f} bull_avg={um:.3f} hit_vs_miss={diff:+.3f} (z={z:+.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
