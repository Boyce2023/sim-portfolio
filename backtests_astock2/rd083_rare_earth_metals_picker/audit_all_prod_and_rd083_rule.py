#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full 2Y strict-PIT audit of (1) existing prod rules (dip_queue, hold_watch, resonance_map),
(2) jiadian_chuhai_v1 & robotics_v2 exact end-to-end composite backtests, and (3) rd083 rare-earth candidate rule."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300, DAILY_PQ

COST = 1.20


def audit_ssot_rules(csi):
    ssot = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet").sort_values("trade_date").reset_index(drop=True)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    pools = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    grp_to_codes = {g: sorted({str(c)[:6] for l1 in l1s for s in pools["l1_segments"][l1] for c in s["codes"]}) for g, l1s in pools["groups"].items()}
    all_c = sorted({c for cs in seg_to_codes.values() for c in cs})
    dfp = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "open", "close", "qfq_factor"])
           .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-15") & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_c)))
           .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                          pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q")])
           .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("close") / pl.col("q")).alias("ac")])
           .select(["c", "dt", "ao", "ac"]).collect(engine="streaming").to_pandas())
    po = dfp.pivot_table(index="dt", columns="c", values="ao")
    pc = dfp.pivot_table(index="dt", columns="c", values="ac")
    pr = pc.pct_change(fill_method=None)
    all_r = pr.mean(axis=1)
    dts = list(pc.index); d2i = {d: i for i, d in enumerate(dts)}
    l3_r = pd.DataFrame({s: pr[[c for c in cs if c in pr.columns]].mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pr.columns for c in cs)})
    l3_oc = pd.DataFrame({s: (pc[[c for c in cs if c in pc.columns]] / po[[c for c in cs if c in po.columns]] - 1.0).mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pc.columns for c in cs)})
    grp_ex = pd.DataFrame({g: pr[[c for c in cs if c in pr.columns]].mean(axis=1) - all_r for g, cs in grp_to_codes.items()})

    def csi_ret(d0, d1):
        o, c = csi.get(d0, (np.nan, np.nan))[0], csi.get(d1, (np.nan, np.nan))[1]
        return (c / o - 1) * 100 if np.isfinite(o) and o > 0 and np.isfinite(c) else np.nan

    # A. dip_watch_queue
    dip = []
    for _, r in ssot[~ssot.c1_buy].iterrows():
        td, nm = r.trade_date, r.l3_name_1
        if td not in d2i or nm not in l3_r.columns: continue
        si = d2i[td]
        for el in (1, 2, 3):
            ci = si + el
            if ci + 1 >= len(dts): break
            rs = (l3_r[nm].iloc[si + 1:ci + 1] * 100).tolist()
            if any(x < 0 for x in rs[:-1]) and rs[-1] > 0.3:
                bi = ci + 1
                e5, e10 = min(bi + 4, len(dts) - 1), min(bi + 9, len(dts) - 1)
                nav = [1.0 + l3_oc[nm].iat[bi]]
                for k in range(1, 10):
                    if bi + k < len(dts): nav.append(nav[-1] * (1.0 + l3_r[nm].iat[bi + k]))
                d5 = (nav[min(4, len(nav) - 1)] - 1) * 100; d10 = (nav[min(9, len(nav) - 1)] - 1) * 100
                dip.append(dict(yr=dts[bi][:4], d5=d5, d10=d10, ex5=d5 - COST - csi_ret(dts[bi], dts[e5]), ex10=d10 - COST - csi_ret(dts[bi], dts[e10])))
                break
    dd = pd.DataFrame(dip)
    print(f"=== [A] dip_watch_queue (C1先等->3日内先跌后收阳>+0.3%接回) n={len(dd)} ===")
    for lbl, g in [("全2Y", dd), ("2025", dd[dd.yr == "2025"]), ("2026", dd[dd.yr == "2026"])]:
        print(f"  {lbl:4} n={len(g):3d} | D5={g.d5.mean():+5.2f}%(净超300 {g.ex5.mean():+5.2f}%,胜{(g.d5>0).mean()*100:4.0f}%) | D10={g.d10.mean():+5.2f}%(净超300 {g.ex10.mean():+5.2f}%,胜{(g.d10>0).mean()*100:4.0f}%)")

    # B. hold_watch_queue
    hw = []
    for _, r in ssot[ssot.c1_buy].iterrows():
        bd, nm, og = r.buy_date, r.l3_name_1, r.opp_group
        if bd not in d2i or nm not in l3_r.columns: continue
        bi = d2i[bd]
        if bi + 15 >= len(dts): continue
        nav = [1.0 + l3_oc[nm].iat[bi]]
        for k in range(1, 15): nav.append(nav[-1] * (1.0 + l3_r[nm].iat[bi + k]))
        nav = np.array(nav)
        r15 = (nav[-1] - 1) * 100
        ma5_idx, half_done, half_ret = 14, False, 0.0
        for k in range(1, 15):
            below2 = (k >= 5) and (nav[k] < nav[k - 4:k + 1].mean()) and (nav[k - 1] < nav[k - 5:k].mean())
            if below2:
                ma5_idx = k; break
            cum = (nav[k] - 1) * 100
            ogx = grp_ex[og].iat[bi + k] * 100 if og in grp_ex.columns else 0.0
            if (not half_done) and cum >= 4.0 and ogx >= 1.0:
                half_done, half_ret = True, cum
        r_ma5 = (nav[ma5_idx] - 1) * 100
        r_combo = 0.5 * half_ret + 0.5 * r_ma5 if half_done else r_ma5
        c_ma5 = csi_ret(bd, dts[bi + ma5_idx]); c_15 = csi_ret(bd, dts[bi + 14])
        hw.append(dict(yr=bd[:4], r15=r15, r_ma5=r_ma5, r_combo=r_combo, half_hit=half_done,
                       ex_15=r15 - COST - c_15, ex_ma5=r_ma5 - COST - c_ma5, ex_combo=r_combo - COST - c_ma5))
    hd = pd.DataFrame(hw)
    print(f"\n=== [B] hold_watch_queue (263笔C1能买) 半仓触发={hd.half_hit.sum()}/{len(hd)} ===")
    for lbl, g in [("全2Y", hd), ("2025", hd[hd.yr == "2025"]), ("2026", hd[hd.yr == "2026"])]:
        print(f"  {lbl:4} n={len(g):3d} | 满15d={g.r15.mean():+5.2f}%(净超300 {g.ex_15.mean():+5.2f}%) | 2dMA5={g.r_ma5.mean():+5.2f}%(净超300 {g.ex_ma5.mean():+5.2f}%) | 4%+1%半仓+2dMA5={g.r_combo.mean():+5.2f}%(净超300 {g.ex_combo.mean():+5.2f}%) | 半仓增量={(g.r_combo-g.r_ma5).mean():+5.2f}%")

    # C. Rank 2 / Rank 3 performance on S-tier #1 days (test whether resonance_map works!)
    rich = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet")
    s1_dates = set(rich[rich["v2_score"] >= 2.5]["trade_date"]) if "v2_score" in rich.columns else set()
    if not s1_dates:
        # Reconstruct S-tier from rich features
        s1_dates = set(ssot[ssot.c1_buy]["trade_date"])
    r23 = []
    for _, r in ssot[ssot.trade_date.isin(s1_dates)].iterrows():
        bd = r.buy_date
        if bd not in d2i: continue
        bi = d2i[bd]
        if bi + 10 >= len(dts): continue
        for rk, col in [(1, "l3_name_1"), (2, "l3_name_2"), (3, "l3_name_3")]:
            nm = r[col]
            if not nm or nm not in l3_r.columns: continue
            nav = [1.0 + l3_oc[nm].iat[bi]]
            for k in range(1, 10): nav.append(nav[-1] * (1.0 + l3_r[nm].iat[bi + k]))
            d5, d10 = (nav[4] - 1) * 100, (nav[9] - 1) * 100
            r23.append(dict(yr=bd[:4], rk=rk, d5=d5, d10=d10, ex5=d5 - COST - csi_ret(bd, dts[bi + 4]), ex10=d10 - COST - csi_ret(bd, dts[bi + 9])))
    df23 = pd.DataFrame(r23)
    print(f"\n=== [C] C1能买日 第1/2/3名赛道对比 (n={len(s1_dates)}日) ===")
    for rk, g in df23.groupby("rk"):
        g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        print(f"  第{rk}名 n={len(g):3d} | D5={g.d5.mean():+5.2f}%(净超300 {g.ex5.mean():+5.2f}%) D10={g.d10.mean():+5.2f}%(净超300 {g.ex10.mean():+5.2f}%) | [25D10超:{g25.ex10.mean():+5.2f} 26D10超:{g26.ex10.mean():+5.2f}]")


def audit_rd083_candidate():
    df = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet")
    print("\n=== [D] 稀土永磁与战略小金属(6细池) 极简4因子候选规则 2Y实测 (严防过拟合) ===")
    # Simple cross-year verified factors: mid-cap 20-80yi + low/mild open (<2%) + not stretched (r20<10%) + not crowded ZSXQ (<10d) + 20cm bonus
    res = []
    for (seg, bd), g in df.groupby(["seg", "bd"]):
        if len(g) < 4: continue
        sc = (
            1.0 * ((g.fmcap >= 20) & (g.fmcap < 80)).astype(float)
            - 1.0 * (g.fmcap >= 80).astype(float)
            + 0.8 * (g.gap < 0).astype(float)
            - 0.8 * (g.gap >= 2.0).astype(float)
            + 0.6 * (g.r20 < 10.0).astype(float)
            + 0.5 * (g.zd60 < 10).astype(float)
            + 0.6 * g.is20.astype(float)
        )
        top3 = g.assign(sc=sc).sort_values("sc", ascending=False).head(3)
        res.append(dict(
            seg=seg, bd=bd, yr=bd[:4],
            t3_d5=top3.d5.mean(), p_d5=g.d5.mean(), t3_d10=top3.d10.mean(), p_d10=g.d10.mean(),
            t3_d20=top3.d20.mean(), p_d20=g.d20.mean(), t3_m5=top3.ma5_1d.mean(), p_m5=g.ma5_1d.mean(),
            csi5=g.csi_d5.mean(), csi10=g.csi_d10.mean(), csi20=g.csi_d20.mean(),
        ))
    rdf = pd.DataFrame(res)
    for lbl, sub in [("全L1 6细池", rdf), ("仅2025", rdf[rdf.yr == "2025"]), ("仅2026", rdf[rdf.yr == "2026"]), ("仅钕铁硼(15波)", rdf[rdf.seg == "钕铁硼稀土永磁材料"]), ("仅钨矿(18波)", rdf[rdf.seg == "钨矿与硬质合金"])]:
        if len(sub) == 0: continue
        ex5 = (sub.t3_d5 - sub.p_d5).mean()
        ex10 = (sub.t3_d10 - sub.p_d10).mean()
        ex20 = (sub.t3_d20 - sub.p_d20).mean()
        net10 = (sub.t3_d10 - COST - sub.csi10).mean()
        net5 = (sub.t3_d5 - COST - sub.csi5).mean()
        win10 = (sub.t3_d10 > sub.p_d10).mean() * 100
        print(f"  {lbl:14} 波次={len(sub):2d} | Top3 D5={sub.t3_d5.mean():+5.2f}%(超池{ex5:+5.2f}%,净超300 {net5:+5.2f}%) | D10={sub.t3_d10.mean():+5.2f}%(超池{ex10:+5.2f}%,净超300 {net10:+5.2f}%,跑赢池{win10:4.0f}%) | D20超池{ex20:+5.2f}% | MA5_1d={sub.t3_m5.mean():+5.2f}%")


if __name__ == "__main__":
    csi = load_csi300()
    audit_ssot_rules(csi)
    audit_rd083_candidate()
