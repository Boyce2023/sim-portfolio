#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD084 Part 3: Cold objective statistical audit (date-clustered t-stats, medians, fill rates,
7-major-group heterogeneity, and 0-bps / 20-bps / 60-bps swing-T friction sensitivity)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import DAILY_PQ

MAT_PQ = ROOT / "sim-portfolio/backtests_astock2/rd084_intraday_entry_and_swing_t/rd084_stock_5m_matrix_2y.parquet"
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"


def clustered_stats(df: pd.DataFrame, col_a: str, col_b: str):
    """Compute date-clustered mean diff (a - b), median diff, day-level win rate, unique days, and clustered t-stat."""
    sub = df[["bd", col_a, col_b]].dropna().copy()
    sub["diff"] = sub[col_a] - sub[col_b]
    day_m = sub.groupby("bd")["diff"].mean()
    n_days = len(day_m)
    if n_days < 3:
        return dict(n_obs=len(sub), n_days=n_days, mean=np.nan, med=np.nan, win=np.nan, t=np.nan, trim=np.nan)
    mu = float(day_m.mean())
    med = float(day_m.median())
    sd = float(day_m.std(ddof=1))
    t = mu / (sd / np.sqrt(n_days)) if sd > 1e-9 else 0.0
    win = float((day_m > 0).mean() * 100.0)
    # 10% trimmed mean across days
    s_vals = np.sort(day_m.to_numpy())
    k = max(1, int(0.1 * n_days))
    trim = float(s_vals[k:-k].mean()) if n_days >= 10 else mu
    return dict(n_obs=len(sub), n_days=n_days, mean=mu, med=med, win=win, t=t, trim=trim)


def main():
    df = pd.read_parquet(MAT_PQ)
    pools = json.loads(POOLS_JSON.read_text())
    l1_to_g = {l1: g for g, l1s in pools["groups"].items() for l1 in l1s}
    seg_to_g = {s["seg"]: l1_to_g[l1] for l1, segs in pools["l1_segments"].items() for s in segs}
    df["grp"] = df["seg"].map(seg_to_g).fillna("其他")

    print("=== [1] 冷血统计显著性检验：按交易日聚类 t 值、中位数、去极值均值、日胜率 (是否真有效还是噪音？) ===")
    checks = [
        ("低开/温和(<2%)：09:35 vs 09:30", df[df.gap < 2], "0935_d5", "open_d5"),
        ("低开/温和(<2%)：14:30 vs 09:30", df[df.gap < 2], "1430_d5", "open_d5"),
        ("高开>=3%全量：回踩-2%(没给尾盘) vs 开买", df[df.gap >= 3], "d2_fb_d5", "open_d5"),
        ("高开>=3%全量：回踩-3%(没给尾盘) vs 开买", df[df.gap >= 3], "d3_fb_d5", "open_d5"),
        ("高开>=3%全量：VWAP均价线 vs 开买", df[df.gap >= 3], "hit_vwap_d5", "open_d5"),
        ("大盘>=100亿&高开>=3%：回踩-2% vs 开买", df[(df.fm >= 100) & (df.gap >= 3)], "d2_fb_d5", "open_d5"),
        ("大盘>=100亿&高开>=3%：回踩-3% vs 开买", df[(df.fm >= 100) & (df.gap >= 3)], "d3_fb_d5", "open_d5"),
        ("大盘>=100亿&高开>=3%：14:30尾盘 vs 开买", df[(df.fm >= 100) & (df.gap >= 3)], "1430_d5", "open_d5"),
        ("中盘40至120亿&爆高开>=4%：回踩-2% vs 开买", df[(df.fm >= 40) & (df.fm < 120) & (df.gap >= 4)], "d2_fb_d5", "open_d5"),
        ("中小盘<80亿&高开>=3%：回踩-2% vs 开买", df[(df.fm < 80) & (df.gap >= 3)], "d2_fb_d5", "open_d5"),
        ("中小盘<80亿&高开>=3%：14:30尾盘 vs 开买", df[(df.fm < 80) & (df.gap >= 3)], "1430_d5", "open_d5"),
    ]
    for lbl, sub, ca, cb in checks:
        st = clustered_stats(sub, ca, cb)
        sig = "统计显著(|t|>=2)" if abs(st["t"]) >= 2.0 else ("偏弱(|t|1.3至2)" if abs(st["t"]) >= 1.3 else "未显著(噪音区)")
        print(f"  {lbl:34} 股日={st['n_obs']:4d} 独立日={st['n_days']:3d} | 日均差={st['mean']:+5.2f}% 中位差={st['med']:+5.2f}% 去极值={st['trim']:+5.2f}% 日胜率={st['win']:4.0f}% | t={st['t']:+5.2f} [{sig}]")

    print("\n=== [2] 7 大类分拆检验：大盘(>=120亿) vs 中小盘(<80亿) 是否真全行业一致？（防一刀切！） ===")
    for gnm, g in df.groupby("grp"):
        if len(g) < 40: continue
        sm = g[g.fm < 80]; bg = g[g.fm >= 120]
        hi_bg = g[(g.fm >= 100) & (g.gap >= 2.5)]
        hi_sm = g[(g.fm < 80) & (g.gap >= 2.5)]
        d_bg = f"D5超={hi_bg.d5_ex.mean():+5.2f}%(n={len(hi_bg)})" if len(hi_bg) >= 5 else f"n={len(hi_bg)}样本不足"
        d_sm = f"D5超={hi_sm.d5_ex.mean():+5.2f}%(n={len(hi_sm)})" if len(hi_sm) >= 5 else f"n={len(hi_sm)}样本不足"
        print(f"  {gnm:8} (n={len(g):3d}) | 全量中小盘D5超={sm.d5_ex.mean():+5.2f}% vs 大盘D5超={bg.d5_ex.mean():+5.2f}% (D10: {sm.d10_ex.mean():+5.2f}% vs {bg.d10_ex.mean():+5.2f}%) | 高开>=2.5%: 中小盘{d_sm} vs 大盘{d_bg}")

    print("\n=== [3] 周期内做 T 摩擦敏感度检验：如果摩擦=0 bps（零成本）和 20 bps（机构低佣），做 T 还输吗？ ===")
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    c1 = ssot[ssot.c1_buy].copy()
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    all_c = sorted({c for cs in seg_to_codes.values() for c in cs})
    daily = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "open", "close", "qfq_factor"])
             .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01") & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_c)))
             .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                            pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q")])
             .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("close") / pl.col("q")).alias("ac")])
             .select(["c", "dt", "ao", "ac"]).collect(engine="streaming").to_pandas())
    po = daily.pivot_table(index="dt", columns="c", values="ao")
    pc = daily.pivot_table(index="dt", columns="c", values="ac")
    pr = pc.pct_change(fill_method=None)
    dts = list(pc.index); d2i = {d: i for i, d in enumerate(dts)}
    l3_r = {s: pr[[c for c in cs if c in pr.columns]].mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pr.columns for c in cs)}
    l3_oc = {s: (pc[[c for c in cs if c in pc.columns]] / po[[c for c in cs if c in po.columns]] - 1.0).mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pc.columns for c in cs)}

    for cost_1w_bps in (0, 20, 60):
        c1w = cost_1w_bps / 10000.0
        out = {k: [] for k in ("hold", "hi3_lo1", "hi4_lo15", "bias5_ma5", "split_lo1")}
        for _, r in c1.iterrows():
            bd, nm = r["buy_date"], r["l3_name_1"]
            if bd not in d2i or nm not in l3_r: continue
            bi = d2i[bd]
            if bi + 15 >= len(dts): continue
            dr = l3_r[nm].iloc[bi:bi + 15].fillna(0.0).to_numpy(float)
            dr[0] = l3_oc[nm].iat[bi]
            nav = np.cumprod(1.0 + dr)
            for rn in out:
                w = 0.5 if rn == "split_lo1" else 1.0
                eq = 1.0 - w * c1w
                for k in range(15):
                    eq *= (1.0 + w * dr[k])
                    if k == 14: eq -= w * c1w; break
                    rkp = dr[k] * 100.0
                    ma5 = nav[max(0, k - 4):k + 1].mean()
                    b5 = (nav[k] / ma5 - 1.0) * 100.0 if ma5 > 0 else 0.0
                    nw = w
                    if rn == "hi3_lo1":
                        if w > 0.6 and rkp >= 3.0: nw = 0.5
                        elif w < 0.9 and rkp <= -1.0: nw = 1.0
                    elif rn == "hi4_lo15":
                        if w > 0.6 and rkp >= 4.0: nw = 0.5
                        elif w < 0.9 and rkp <= -1.5: nw = 1.0
                    elif rn == "bias5_ma5":
                        if w > 0.6 and b5 >= 5.0: nw = 0.5
                        elif w < 0.9 and b5 <= 0.0: nw = 1.0
                    elif rn == "split_lo1":
                        if w < 0.9 and k <= 5 and rkp <= -1.0: nw = 1.0
                    if abs(nw - w) > 1e-6:
                        eq -= abs(nw - w) * c1w; w = nw
                out[rn].append((eq - 1.0) * 100.0)
        b = np.array(out["hold"])
        parts = []
        for rn, lbl in [("hi3_lo1", "高潮3卖/分歧1买"), ("hi4_lo15", "高潮4卖/分歧1.5买"), ("bias5_ma5", "乖离5卖/MA5买"), ("split_lo1", "首半仓/分歧1加")]:
            v = np.array(out[rn])
            diff = v - b
            t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
            parts.append(f"{lbl}:{diff.mean():+.2f}%(t={t:+.1f})")
        print(f"  单边摩擦={cost_1w_bps:2d}bps | 买完不动={b.mean():+5.2f}% | " + " | ".join(parts))


if __name__ == "__main__":
    main()
