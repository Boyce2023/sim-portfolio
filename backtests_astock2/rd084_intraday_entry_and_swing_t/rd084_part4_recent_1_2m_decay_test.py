#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD084 Part 4: Objective strict-PIT test of Buwen's recency hypothesis:
Does recent 1-2 month (20d/40d) strength & regime decay (historically strong but weak in recent 1-2m)
predict next-wave performance across (A) 199 C1 buys and (B) 90 Rare Earth waves + live 11 NdFeB recency table?"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300, DAILY_PQ

MAT_PQ = ROOT / "sim-portfolio/backtests_astock2/rd084_intraday_entry_and_swing_t/rd084_stock_5m_matrix_2y.parquet"
WAVES_RE = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
COST = 1.20


def day_clustered_t(df, col):
    dm = df.groupby("bd")[col].mean().dropna()
    if len(dm) < 5: return np.nan, len(dm)
    sd = dm.std(ddof=1)
    return float(dm.mean() / (sd / np.sqrt(len(dm)))) if sd > 1e-9 else 0.0, len(dm)


def main():
    mat = pd.read_parquet(MAT_PQ)
    wre = pd.read_parquet(WAVES_RE)
    pools = json.loads(POOLS_JSON.read_text())
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    nd_codes = seg_to_codes["钕铁硼稀土永磁材料"]
    all_c = sorted(set(mat["code"].unique()) | set(wre["code"].unique()) | set(nd_codes))

    # Load 2024-01-01..2026-12-22 for 250d lookbacks prior to 2025-01-02
    daily = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "close", "qfq_factor"])
             .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2023-12-01") & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_c)))
             .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                            (pl.col("close") / pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0)).alias("ac")])
             .select(["c", "dt", "ac"]).collect(engine="streaming").to_pandas())
    pc = daily.pivot_table(index="dt", columns="c", values="ac")
    pr = pc.pct_change(fill_method=None) * 100.0
    dts = list(pc.index); d2i = {d: i for i, d in enumerate(dts)}

    sfc = (pl.scan_parquet(SFC_PQ).select(["code6", "name", "date"])
           .filter((pl.col("code6").is_in(nd_codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2026-11-01"))
           .collect(engine="streaming").to_pandas())
    nm_map = sfc.sort_values("date").groupby("code6")["name"].last().to_dict()

    def attach_recency(df_in, bd_col="bd"):
        # For each (seg, bd), compute strictly PIT (up to td = previous trading day before bd)
        # relative return & up/down asymmetry over W = 20d (1m), 40d (2m), 60d (3m), 180d (9m)
        rec_rows = []
        for (seg, bd), g in df_in.groupby(["seg", bd_col]):
            if bd not in d2i: continue
            ti = d2i[bd] - 1
            if ti < 60: continue
            cs = [c for c in g["code"].unique() if c in pc.columns]
            if len(cs) < 4: continue
            # Relative return vs pool for W=20, 40, 60, 180
            feats = {c: {} for c in cs}
            for W, wn in [(20, "1m"), (40, "2m"), (60, "3m"), (180, "9m")]:
                lo = max(0, ti - W)
                # Return over window
                r_w = (pc.iloc[ti][cs] / pc.iloc[lo][cs] - 1.0) * 100.0
                r_ex = r_w - r_w.mean()
                # Up/down day asymmetry over window
                sub = pr.iloc[lo + 1:ti + 1][cs]
                ps = sub.mean(axis=1)
                um, dm = ps >= 1.0, ps <= -1.0
                if um.sum() < 3 or dm.sum() < 3:
                    um, dm = ps > 0, ps < 0
                for c in cs:
                    u = (sub[c][um] - ps[um]).mean() if um.sum() else np.nan
                    d = (sub[c][dm] - ps[dm]).mean() if dm.sum() else np.nan
                    feats[c][f"rel_{wn}"] = float(r_ex.get(c, np.nan))
                    feats[c][f"asym_{wn}"] = float((u if np.isfinite(u) else 0.0) + (d if np.isfinite(d) else 0.0))
                    feats[c][f"up_{wn}"] = float(u) if np.isfinite(u) else np.nan
            for _, row in g.iterrows():
                c = row["code"]
                if c not in feats: continue
                out = row.to_dict()
                out.update(feats[c])
                rec_rows.append(out)
        return pd.DataFrame(rec_rows)

    m_rec = attach_recency(mat)
    print(f"=== [1] 全行业 C1 193 笔 (n={len(m_rec)} 股日)：历史(9个月) vs 近期(1至2个月) 四象限严格 PIT 检验 ===")
    for win_lbl, col_r in [("近期1个月(20日)相对涨幅", "rel_1m"), ("近期2个月(40日)相对涨幅", "rel_2m"),
                           ("近期1个月(20日)涨多跌少", "asym_1m"), ("近期2个月(40日)涨多跌少", "asym_2m")]:
        col_l = "rel_9m" if col_r.startswith("rel") else "asym_9m"
        print(f"\n  -- 指标：{win_lbl} vs 历史9个月 --")
        q1 = (m_rec[col_l] > 0) & (m_rec[col_r] > 0)
        q2 = (m_rec[col_l] > 0) & (m_rec[col_r] <= 0)
        q3 = (m_rec[col_l] <= 0) & (m_rec[col_r] > 0)
        q4 = (m_rec[col_l] <= 0) & (m_rec[col_r] <= 0)
        for qlbl, qm in [
            ("Q1 历史强 + 近期仍强(真强势)", q1),
            ("Q2 历史强 + 近期转差(老龙衰败)", q2),
            ("Q3 历史弱 + 近期转强(新晋崛起)", q3),
            ("Q4 历史弱 + 近期仍弱(长期弱票)", q4),
        ]:
            g = m_rec[qm]
            g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
            t5, nd = day_clustered_t(g, "d5_ex")
            t10, _ = day_clustered_t(g, "d10_ex")
            print(f"    {qlbl:24} n={len(g):4d} | D1超={g.d1_ex.mean():+5.2f}% D5超={g.d5_ex.mean():+5.2f}%(t={t5:+4.1f}) D10超={g.d10_ex.mean():+5.2f}%(t={t10:+4.1f}) | [25D10:{g25.d10_ex.mean():+5.2f} 26D10:{g26.d10_ex.mean():+5.2f}]")

    # Compare rolling window lengths (1m vs 2m vs 3m vs 9m) Top-3 picking on C1
    print("\n=== [2] 严格 PIT 选 Top3 窗口对比：按近 1个月 / 2个月 / 3个月 / 9个月 选前 3 ===")
    for fn, flbl in [("rel_1m", "近1个月相对强"), ("rel_2m", "近2个月相对强"), ("rel_3m", "近3个月相对强"), ("rel_9m", "近9个月相对强"),
                     ("asym_1m", "近1个月涨多跌少"), ("asym_2m", "近2个月涨多跌少"), ("asym_3m", "近3个月涨多跌少"), ("asym_9m", "近9个月涨多跌少"),
                     ("up_1m", "近1个月只看涨多"), ("up_2m", "近2个月只看涨多")]:
        t_rows = []
        for (seg, bd), g in m_rec.groupby(["seg", "bd"]):
            gg = g.dropna(subset=[fn]).sort_values(fn, ascending=False)
            if len(gg) < 4: continue
            t3 = gg.head(3)
            t_rows.append(dict(yr=bd[:4], bd=bd, d1=t3.d1_ex.mean(), d5=t3.d5_ex.mean(), d10=t3.d10_ex.mean(),
                               net10=(t3.open_d10 - COST - t3.cr10).mean(), win10=float(t3.d10_ex.mean() > 0)))
        td = pd.DataFrame(t_rows)
        t25, t26 = td[td.yr == "2025"], td[td.yr == "2026"]
        t10_v = td.d10.mean() / (td.d10.std(ddof=1) / np.sqrt(len(td)))
        print(f"  {flbl:14} n={len(td):3d} | D1超池={td.d1.mean():+5.2f}% D5超池={td.d5.mean():+5.2f}% D10超池={td.d10.mean():+5.2f}%(t={t10_v:+4.1f},胜{td.win10.mean()*100:4.0f}%,净超300 {td.net10.mean():+5.2f}%) | [25:{t25.d10.mean():+5.2f} 26:{t26.d10.mean():+5.2f}]")

    # Rare Earth 90 waves recency test
    r_rec = attach_recency(wre)
    print(f"\n=== [3] 稀土永磁与战略小金属 (90 波次 n={len(r_rec)})：近期 1至2个月 vs 历史 9个月 四象限 ===")
    q1 = (r_rec.asym_9m > 0) & (r_rec.asym_2m > 0)
    q2 = (r_rec.asym_9m > 0) & (r_rec.asym_2m <= 0)
    q3 = (r_rec.asym_9m <= 0) & (r_rec.asym_2m > 0)
    q4 = (r_rec.asym_9m <= 0) & (r_rec.asym_2m <= 0)
    for qlbl, qm in [("Q1 历史强+近2月仍强", q1), ("Q2 历史强+近2月转差", q2), ("Q3 历史弱+近2月转强", q3), ("Q4 历史弱+近2月仍弱", q4)]:
        g = r_rec[qm]
        g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        print(f"  {qlbl:18} n={len(g):3d} | D1超={g.d1_ex.mean():+5.2f}% D5超={g.d5_ex.mean():+5.2f}% D10超={g.d10_ex.mean():+5.2f}% D20超={g.d20_ex.mean():+5.2f}% | [25D10:{g25.d10_ex.mean():+5.2f} 26D10:{g26.d10_ex.mean():+5.2f}]")

    # Live snapshot (as of 2026-12-22 close, strictly PIT for today!) for all 11 NdFeB stocks: 1m vs 2m vs 6m vs 1y!
    print("\n=== [4] 截至昨日收盘 (2026-12-22) 钕铁硼 11 票近期状态透视（区分「最近1至2个月真强」vs「历史强但近期已掉队」） ===")
    ti = len(dts) - 1
    rows_live = []
    for c in nd_codes:
        if c not in pc.columns: continue
        d = {"code": c, "name": nm_map.get(c, c)}
        for W, wn in [(20, "1m"), (40, "2m"), (60, "3m"), (120, "6m"), (240, "1y")]:
            lo = max(0, ti - W)
            d[f"r_{wn}"] = (pc.iloc[ti][c] / pc.iloc[lo][c] - 1.0) * 100.0
            sub = pr.iloc[lo + 1:ti + 1][nd_codes]
            ps = sub.mean(axis=1)
            um, dm = ps >= 1.0, ps <= -1.0
            if um.sum() < 3 or dm.sum() < 3: um, dm = ps > 0, ps < 0
            u = (sub[c][um] - ps[um]).mean() if um.sum() else 0.0
            dn = (sub[c][dm] - ps[dm]).mean() if dm.sum() else 0.0
            d[f"a_{wn}"] = u + dn
        rows_live.append(d)
    ldf = pd.DataFrame(rows_live).sort_values("r_1m", ascending=False)
    for _, r in ldf.iterrows():
        flag = "近期真强" if (r.r_1m > 0 and r.a_2m > 0) else ("历史强但近2月转差!" if (r.r_1y > 15 and r.r_2m < 0) else ("近1月刚启动" if r.r_1m > 5 else "近期偏弱"))
        print(f"  {r['name']:5}({r.code}) | 近1月={r.r_1m:+6.1f}%(涨跌分{r.a_1m:+5.2f}) | 近2月={r.r_2m:+6.1f}%(分{r.a_2m:+5.2f}) | 近3月={r.r_3m:+6.1f}% | 近6月={r.r_6m:+6.1f}% | 近1年={r.r_1y:+6.1f}% | {flag}")


if __name__ == "__main__":
    main()
