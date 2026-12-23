#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD083 Part 2: First-principles Upside/Downside Capture (涨时涨得多、跌时跌得少) strict-PIT 2Y backtest
for (1) 11 NdFeB stocks, (2) all 6 Rare Earth & Strategic Metals segments, (3) all 263 C1 buys across 221 tracks."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300, DAILY_PQ

POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
DELIST_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
WAVES_PQ = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
COST = 1.20


def load_px_and_names(codes):
    cols = ["ticker", "date", "open", "high", "low", "close", "qfq_factor"]
    dfs = []
    for p in (DAILY_PQ, DELIST_PQ):
        if p.exists():
            d = (pl.scan_parquet(p).select(cols)
                 .filter((pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01"))
                 .with_columns([
                     pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
                     pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                     pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q"),
                 ])
                 .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("high") / pl.col("q")).alias("ah"),
                                (pl.col("low") / pl.col("q")).alias("al"), (pl.col("close") / pl.col("q")).alias("ac")])
                 .select(["code", "dt", "ao", "ah", "al", "ac"]).collect(engine="streaming").to_pandas())
            dfs.append(d)
    px = pd.concat(dfs, ignore_index=True).drop_duplicates(["code", "dt"]).sort_values(["code", "dt"])
    sfc = (pl.scan_parquet(SFC_PQ).select(["code6", "name", "date", "is_st"])
           .filter((pl.col("code6").is_in(codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01"))
           .collect(engine="streaming").to_pandas())
    nm_map = sfc.sort_values("date").groupby("code6")["name"].last().to_dict()
    return px, nm_map


def main():
    pools = json.loads(POOLS_JSON.read_text())
    csi = load_csi300()
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    re_segs = [s["seg"] for s in pools["l1_segments"]["稀土永磁与战略小金属"]]
    nd_codes = seg_to_codes["钕铁硼稀土永磁材料"]
    re_codes = sorted({c for s in re_segs for c in seg_to_codes[s]})

    # 1. Exact 2Y Up-Day / Down-Day Capture table for all 11 NdFeB stocks (2025-01-02 to 2026-12-22)
    px, nm_map = load_px_and_names(re_codes)
    pc = px.pivot_table(index="dt", columns="code", values="ac")
    pr = pc.pct_change(fill_method=None) * 100.0
    dts = list(pc.index); d2i = {d: i for i, d in enumerate(dts)}

    pr_nd = pr[[c for c in nd_codes if c in pr.columns]].loc["2025-01-02":]
    pool_r = pr_nd.mean(axis=1)
    up_mask = pool_r >= 1.5     # 板块明显上涨日 (>=+1.5%)
    dn_mask = pool_r <= -1.5    # 板块明显下跌日 (<=-1.5%)
    up_all = pool_r > 0
    dn_all = pool_r < 0
    print(f"=== [1] 钕铁硼 11 票近 2 年(2025-2026)「涨时多涨、跌时少跌」实测 (大涨日={up_mask.sum()}天, 大跌日={dn_mask.sum()}天) ===")
    rows = []
    for c in nd_codes:
        if c not in pr_nd.columns: continue
        s = pr_nd[c]
        up_big = (s[up_mask] - pool_r[up_mask]).mean()
        dn_big = (s[dn_mask] - pool_r[dn_mask]).mean()  # >0 means fell LESS than pool!
        up_abs = s[up_mask].mean()
        dn_abs = s[dn_mask].mean()
        up_ratio = s[up_all].sum() / pool_r[up_all].sum() if pool_r[up_all].sum() > 0 else np.nan
        dn_ratio = s[dn_all].sum() / pool_r[dn_all].sum() if pool_r[dn_all].sum() < 0 else np.nan  # <1 means fell less!
        # Also split 2025 vs 2026
        m25, m26 = pr_nd.index < "2026-01-01", pr_nd.index >= "2026-01-01"
        asym25 = (s[up_mask & m25] - pool_r[up_mask & m25]).mean() + (s[dn_mask & m25] - pool_r[dn_mask & m25]).mean()
        asym26 = (s[up_mask & m26] - pool_r[up_mask & m26]).mean() + (s[dn_mask & m26] - pool_r[dn_mask & m26]).mean()
        # Total 2Y return
        valid = pc[c].loc["2025-01-02":].dropna()
        tot2y = (valid.iloc[-1] / valid.iloc[0] - 1) * 100 if len(valid) > 10 else np.nan
        # Recent 60d asymmetry (as of 2026-12-22, strictly PIT for today!)
        s60, p60 = s.iloc[-60:], pool_r.iloc[-60:]
        u60 = (s60[p60 >= 1.0] - p60[p60 >= 1.0]).mean() if (p60 >= 1.0).sum() >= 3 else np.nan
        d60 = (s60[p60 <= -1.0] - p60[p60 <= -1.0]).mean() if (p60 <= -1.0).sum() >= 3 else np.nan
        rows.append(dict(code=c, name=nm_map.get(c, c), up_abs=up_abs, up_ex=up_big, dn_abs=dn_abs, dn_ex=dn_big,
                         asym=up_big + dn_big, up_ratio=up_ratio, dn_ratio=dn_ratio, asym25=asym25, asym26=asym26,
                         tot2y=tot2y, u60=u60, d60=d60, asym60=(u60 or 0) + (d60 or 0)))
    nd_tbl = pd.DataFrame(rows).sort_values("asym", ascending=False)
    for _, r in nd_tbl.iterrows():
        print(f"  {r['name']:5}({r.code}) | 板块大涨日均{r.up_abs:+5.2f}%(超池{r.up_ex:+5.2f}%) | 板块大跌日均{r.dn_abs:+5.2f}%(抗跌{r.dn_ex:+5.2f}%) | 涨多跌少总分={r.asym:+5.2f}% [25:{r.asym25:+5.2f} 26:{r.asym26:+5.2f}] | 涨/跌捕手={r.up_ratio:.2f}/{r.dn_ratio:.2f} | 近60日={r.asym60:+5.2f}% | 2Y累涨={r.tot2y:+6.1f}%")

    # 2. STRICT PIT Walk-Forward Test on ALL 90 waves of 稀土永磁与战略小金属:
    # Before wave date td, compute rolling W-day (60d / 120d) Up-Day Excess & Down-Day Excess strictly <= td!
    waves = pd.read_parquet(WAVES_PQ)
    print("\n=== [2] 严格 PIT 滚窗实测：按开买前过去 W 天「涨多跌少」选 Top3（零成交额/零市值过滤）===")
    for W in (60, 120, 250):
        for mode_nm, w_up, w_dn in [("涨多+跌少等权", 1.0, 1.0), ("偏重涨多(2:1)", 2.0, 1.0), ("偏重抗跌(1:2)", 1.0, 2.0), ("只看涨多", 1.0, 0.0), ("只看抗跌", 0.0, 1.0)]:
            recs = []
            for (seg, td, bd), g in waves.groupby(["seg", "td", "bd"]):
                if td not in d2i or len(g) < 4: continue
                ti = d2i[td]
                lo = max(0, ti - W + 1)
                cs = [c for c in g["code"] if c in pr.columns]
                sub_pr = pr.iloc[lo:ti + 1][cs]
                pool_s = sub_pr.mean(axis=1)
                um = pool_s >= 1.0
                dm = pool_s <= -1.0
                if um.sum() < 4 or dm.sum() < 4:
                    um = pool_s > 0; dm = pool_s < 0
                sc = {}
                for c in cs:
                    u_ex = (sub_pr[c][um] - pool_s[um]).mean()
                    d_ex = (sub_pr[c][dm] - pool_s[dm]).mean()
                    sc[c] = w_up * (u_ex if np.isfinite(u_ex) else 0.0) + w_dn * (d_ex if np.isfinite(d_ex) else 0.0)
                gg = g.assign(sc=g["code"].map(sc)).dropna(subset=["sc"]).sort_values("sc", ascending=False)
                t3 = gg.head(3)
                recs.append(dict(seg=seg, yr=bd[:4], d1_ex=t3.d1.mean() - g.d1.mean(), d5_ex=t3.d5.mean() - g.d5.mean(),
                                 d10_ex=t3.d10.mean() - g.d10.mean(), d20_ex=t3.d20.mean() - g.d20.mean(),
                                 d5_net=t3.d5.mean() - COST - g.csi_d5.mean(), d10_net=t3.d10.mean() - COST - g.csi_d10.mean(),
                                 win10=float(t3.d10.mean() > g.d10.mean())))
            rd = pd.DataFrame(recs)
            r25, r26, rnd = rd[rd.yr == "2025"], rd[rd.yr == "2026"], rd[rd.seg == "钕铁硼稀土永磁材料"]
            print(f"  W={W:3d}d {mode_nm:12} n={len(rd):2d} | D1超池={rd.d1_ex.mean():+5.2f}% D5超池={rd.d5_ex.mean():+5.2f}% D10超池={rd.d10_ex.mean():+5.2f}%(胜{rd.win10.mean()*100:4.0f}%) D20超池={rd.d20_ex.mean():+5.2f}% | [25:{r25.d10_ex.mean():+5.2f} 26:{r26.d10_ex.mean():+5.2f}] | 仅钕铁硼D10超={rnd.d10_ex.mean():+5.2f}% D5超={rnd.d5_ex.mean():+5.2f}%")

    # 3. FULL MARKET 221-L3 263 C1 BUYS STRICT PIT TEST of "涨多跌少"!
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    c1 = ssot[ssot.c1_buy].copy()
    need_c = sorted({c for nm in c1["l3_name_1"].unique() for c in seg_to_codes.get(nm, [])})
    px_all, _ = load_px_and_names(need_c)
    po_a = px_all.pivot_table(index="dt", columns="code", values="ao")
    pc_a = px_all.pivot_table(index="dt", columns="code", values="ac")
    ph_a = px_all.pivot_table(index="dt", columns="code", values="ah")
    pl_a = px_all.pivot_table(index="dt", columns="code", values="al")
    pr_a = pc_a.pct_change(fill_method=None) * 100.0
    dts_a = list(pc_a.index); d2i_a = {d: i for i, d in enumerate(dts_a)}

    print(f"\n=== [3] 全行业 221 赛道 263 笔 C1 能买日：严格 PIT「涨多跌少」选 Top3 实测（零市值/零成交额过滤） ===")
    for W in (60, 120):
        for mode_nm, w_up, w_dn in [("涨多+跌少(1:1)", 1.0, 1.0), ("偏重涨多(2:1)", 2.0, 1.0), ("只看涨多", 1.0, 0.0), ("只看抗跌", 0.0, 1.0), ("追竞价高开(反面教材)", -99, -99)]:
            recs = []
            for _, r in c1.iterrows():
                td, bd, nm = r.trade_date, r.buy_date, r.l3_name_1
                if td not in d2i_a or bd not in d2i_a: continue
                ti, bi = d2i_a[td], d2i_a[bd]
                if bi + 10 >= len(dts_a): continue
                cs = [c for c in seg_to_codes.get(nm, []) if c in pc_a.columns]
                # Buyable check (exclude yizi / suspended)
                buy_c = []
                for c in cs:
                    p0, o1 = pc_a.iat[ti, pc_a.columns.get_loc(c)], po_a.iat[bi, po_a.columns.get_loc(c)]
                    if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0): continue
                    gap = (o1 / p0 - 1) * 100
                    lim = 19.5 if c.startswith(("30", "68")) else 9.5
                    if gap >= lim and ph_a.iat[bi, ph_a.columns.get_loc(c)] == pl_a.iat[bi, pl_a.columns.get_loc(c)]: continue
                    buy_c.append((c, gap, o1))
                if len(buy_c) < 4: continue
                bcs = [x[0] for x in buy_c]
                lo = max(0, ti - W + 1)
                sub_pr = pr_a.iloc[lo:ti + 1][bcs]
                pool_s = sub_pr.mean(axis=1)
                um, dm = pool_s >= 1.0, pool_s <= -1.0
                if um.sum() < 4 or dm.sum() < 4:
                    um, dm = pool_s > 0, pool_s < 0
                c_rows = []
                for c, gap, o1 in buy_c:
                    ci = pc_a.columns.get_loc(c)
                    d1 = (pc_a.iat[bi, ci] / o1 - 1) * 100
                    d5 = (pc_a.iat[min(bi + 4, len(dts_a) - 1), ci] / o1 - 1) * 100
                    d10 = (pc_a.iat[min(bi + 9, len(dts_a) - 1), ci] / o1 - 1) * 100
                    if w_up == -99:
                        sc = gap
                    else:
                        u_ex = (sub_pr[c][um] - pool_s[um]).mean()
                        d_ex = (sub_pr[c][dm] - pool_s[dm]).mean()
                        sc = w_up * (u_ex if np.isfinite(u_ex) else 0.0) + w_dn * (d_ex if np.isfinite(d_ex) else 0.0)
                    c_rows.append((sc, d1, d5, d10))
                cdf = pd.DataFrame(c_rows, columns=["sc", "d1", "d5", "d10"]).dropna()
                if len(cdf) < 4: continue
                t3 = cdf.sort_values("sc", ascending=False).head(3)
                co, c10 = csi.get(bd, (np.nan, np.nan))[0], csi.get(dts_a[min(bi + 9, len(dts_a) - 1)], (np.nan, np.nan))[1]
                cr10 = (c10 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c10) else np.nan
                recs.append(dict(yr=bd[:4], d1_ex=t3.d1.mean() - cdf.d1.mean(), d5_ex=t3.d5.mean() - cdf.d5.mean(),
                                 d10_ex=t3.d10.mean() - cdf.d10.mean(), t3_d10=t3.d10.mean(), p_d10=cdf.d10.mean(),
                                 net10=t3.d10.mean() - COST - cr10, win10=float(t3.d10.mean() > cdf.d10.mean())))
            rd = pd.DataFrame(recs)
            r25, r26 = rd[rd.yr == "2025"], rd[rd.yr == "2026"]
            print(f"  W={W:3d}d {mode_nm:16} n={len(rd):3d} | D1超池={rd.d1_ex.mean():+5.2f}% D5超池={rd.d5_ex.mean():+5.2f}% D10={rd.t3_d10.mean():+5.2f}%(超池{rd.d10_ex.mean():+5.2f}%,净超300 {rd.net10.mean():+5.2f}%,跑赢池{rd.win10.mean()*100:4.0f}%) | [25超:{r25.d10_ex.mean():+5.2f} 26超:{r26.d10_ex.mean():+5.2f}]")


if __name__ == "__main__":
    main()
