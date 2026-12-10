#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Analyze severe-anomaly (<=15% headroom) piercing behavior & D15 returns across market regimes (2021-2026)."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_abn15_market_regime_20261210")


def summarize_block(df: pd.DataFrame, group_col: str, order: list[str], title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'分组':<18} {'N':>5} {'日数':>4} {'次日破%':>7} {'3日破%':>7} {'次日触%':>7} {'次日板%':>7} {'可买N':>5} {'T1等权%':>8} {'T1胜率%':>7} {'T1盈亏比':>7} {'T1超300':>8} {'T3等权%':>8} {'大面%':>6}")
    rows = {}
    for k in order:
        g = df[df[group_col] == k]
        if not len(g):
            continue
        b = g[g["buyable"] == 1].dropna(subset=["r_t1"])
        # Date-equal-weight for piercing rate AND returns (Rule D15!)
        p1_ew = g.groupby("buy_date")["pierce_d1"].mean().mean() * 100.0
        p3_ew = g.groupby("buy_date")["pierce_3d"].mean().mean() * 100.0
        th_ew = g.groupby("buy_date")["touch_d1"].mean().mean() * 100.0
        zt_ew = g.groupby("buy_date")["zt_d1"].mean().mean() * 100.0
        if len(b):
            t1_day = b.groupby("buy_date")["r_t1"].mean()
            t1_ex = b.groupby("buy_date").apply(lambda x: (x["r_t1"] - x["c3_r1"]).mean(), include_groups=False)
            t3_day = b.dropna(subset=["r_t3"]).groupby("buy_date")["r_t3"].mean()
            w = b.loc[b["r_t1"] > 0, "r_t1"]
            l = b.loc[b["r_t1"] <= 0, "r_t1"]
            plr = (w.mean() / abs(l.mean())) if len(w) and len(l) else 0.0
            wr = (b["r_t1"] > 0).mean() * 100.0
            bl7 = (b["r_t1"] <= -7.0).mean() * 100.0
            t1m, exm, t3m = t1_day.mean(), t1_ex.mean(), (t3_day.mean() if len(t3_day) else np.nan)
        else:
            t1m = wr = plr = exm = t3m = bl7 = np.nan
        rows[k] = (g, b)
        print(f"{k:<18} {len(g):>5d} {g['buy_date'].nunique():>4d} {p1_ew:>6.1f}% {p3_ew:>6.1f}% {th_ew:>6.1f}% {zt_ew:>6.1f}% {len(b):>5d} {t1m:>+7.2f}% {wr:>6.1f}% {plr:>7.2f} {exm:>+7.2f}% {t3m:>+7.2f}% {bl7:>5.1f}%")
    if len(order) >= 2 and order[0] in rows and order[-1] in rows:
        g_hi, b_hi = rows[order[0]]
        g_lo, b_lo = rows[order[-1]]
        # Two-sample day-level t-test on piercing_3d and buyable r_t1
        s_hi = g_hi.groupby("buy_date")["pierce_3d"].mean()
        s_lo = g_lo.groupby("buy_date")["pierce_3d"].mean()
        t_p3, p_p3 = stats.ttest_ind(s_hi, s_lo, equal_var=False) if (len(s_hi) > 5 and len(s_lo) > 5) else (np.nan, np.nan)
        r_hi = b_hi.groupby("buy_date")["r_t1"].mean()
        r_lo = b_lo.groupby("buy_date")["r_t1"].mean()
        t_r1, p_r1 = stats.ttest_ind(r_hi, r_lo, equal_var=False) if (len(r_hi) > 5 and len(r_lo) > 5) else (np.nan, np.nan)
        print(f"  [显著性检验 {order[0]} vs {order[-1]}] 3日破异动差={(s_hi.mean()-s_lo.mean())*100:+.1f}pp (p={p_p3:.4f}) | T1等权收益差={r_hi.mean()-r_lo.mean():+.2f}% (p={p_r1:.4f})")


def main() -> int:
    df = pd.read_parquet(OUT_DIR / "abn15_events_2021_2026.parquet")
    df["yr"] = df["buy_date"].str[:4]
    df["era"] = np.where(df["buy_date"] < "2024-09-24", "21-24前924", np.where(df["buy_date"] < "2025-01-01", "24年924牛", np.where(df["yr"] == "2025", "2025年", "2026年")))

    # Regime 1: SH Index 20D trend (strictly T-1)
    df["reg_idx"] = np.where((df["sh_ret20"] >= 0.05) & (df["sh_above_ma20"] == 1), "1_大盘强(20d>=+5%)",
                    np.where((df["sh_ret20"] <= -0.03) & (df["sh_above_ma20"] == 0), "3_大盘弱(20d<=-3%)", "2_大盘震荡"))
    # Regime 2: Short-term market breadth (strictly T-1 5D avg ZT & DT)
    df["reg_zt"] = np.where((df["zt_ma5"] >= 75) & (df["dt_ma5"] <= 10), "1_情绪强(涨停>=75)",
                   np.where((df["zt_ma5"] <= 45) | (df["dt_ma5"] >= 20), "3_情绪弱(冰点/跌停)", "2_情绪常规"))

    summarize_block(df, "reg_idx", ["1_大盘强(20d>=+5%)", "2_大盘震荡", "3_大盘弱(20d<=-3%)"], "全市场(0<余量<=15%) 按口径1: 上证20日趋势")
    summarize_block(df, "reg_zt", ["1_情绪强(涨停>=75)", "2_情绪常规", "3_情绪弱(冰点/跌停)"], "全市场(0<余量<=15%) 按口径2: 短线涨跌停活跃度")
    summarize_block(df[df["is_20cm"] == 0], "reg_idx", ["1_大盘强(20d>=+5%)", "2_大盘震荡", "3_大盘弱(20d<=-3%)"], "仅10cm主板(0<余量<=15%) 按大盘趋势")
    summarize_block(df[df["is_20cm"] == 1], "reg_idx", ["1_大盘强(20d>=+5%)", "2_大盘震荡", "3_大盘弱(20d<=-3%)"], "仅20cm创科(0<余量<=15%) 按大盘趋势")
    summarize_block(df[df["space"] <= 10.0], "reg_idx", ["1_大盘强(20d>=+5%)", "2_大盘震荡", "3_大盘弱(20d<=-3%)"], "极致逼近(0<余量<=10%, 1板即破) 按大盘趋势")
    summarize_block(df[(df["t1_is_zt"] == 1) & (df["is_20cm"] == 0)], "reg_idx", ["1_大盘强(20d>=+5%)", "2_大盘震荡", "3_大盘弱(20d<=-3%)"], "10cm昨涨停连板股逼近异动(<=15%) 按大盘趋势")
    summarize_block(df, "era", ["21-24前924", "24年924牛", "2025年", "2026年"], "D15 四时代拆解(检验2024前/924/2025/2026一致性)")

    # Sub-check: Inside 2025-2026 ONLY (recent regime!)
    rec = df[df["buy_date"] >= "2025-01-01"]
    summarize_block(rec, "reg_idx", ["1_大盘强(20d>=+5%)", "2_大盘震荡", "3_大盘弱(20d<=-3%)"], "近两年(2025-2026)大盘强弱对比")
    summarize_block(rec, "reg_zt", ["1_情绪强(涨停>=75)", "2_情绪常规", "3_情绪弱(冰点/跌停)"], "近两年(2025-2026)短线情绪强弱对比")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
