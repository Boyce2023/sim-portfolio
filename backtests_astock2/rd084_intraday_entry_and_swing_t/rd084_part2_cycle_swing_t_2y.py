#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD084 Part 2: Holding-period cost-reduction & swing-T 2Y strict-PIT backtest (120 bps round-trip / 60 bps half-trip):
Tests (1) climax-day sell-half & divergence-day re-buy, (2) climax-day sell-half keep cash,
(3) 50% day-1 + 50% add on first divergence day (<=D5), (4) stock-level overextension (+7% / MA5+8%) sell-half & re-buy."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300, DAILY_PQ

SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
WAVES_RE = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
COST_ONE_WAY = 0.0060  # 60 bps one-way (= 120 bps round-trip)


def sim_track_rules(nav_oc, daily_r, vr20_s, csi_r_end, H=15):
    """Simulate position path w[k] in [0,1] across days k=0..H-1 (buy at day 0 open, exit at day H-1 close or 2d-MA5).
    Strict PIT: decision at close of day k changes weight from day k+1 onward (pays COST_ONE_WAY * |dw|)."""
    # Daily return series from open of day 0: r[0] = open->close of day 0; r[k] = close(k-1)->close(k)
    r = np.zeros(H)
    r[0] = nav_oc[0] - 1.0
    for k in range(1, H):
        r[k] = daily_r[k]
    # Compute 2d-below-MA5 exit index (strictly PIT on cumulative nav)
    nav = np.cumprod(1.0 + r)
    exit_k = H - 1
    for k in range(5, H):
        if nav[k] < nav[k - 4:k + 1].mean() and nav[k - 1] < nav[k - 5:k].mean():
            exit_k = k
            break

    def run_path(rule_name, end_k):
        # Returns (net_ret_pct, max_dd_pct, n_t_trades, avg_exposure)
        w = 0.5 if rule_name.startswith("split50_") else 1.0
        eq = 1.0 - w * COST_ONE_WAY
        peak = eq
        mdd = 0.0
        trades = 0
        w_sum = 0.0
        for k in range(end_k + 1):
            eq *= (1.0 + w * r[k])
            if eq > peak: peak = eq
            dd = (eq / peak - 1.0) * 100.0
            if dd < mdd: mdd = dd
            w_sum += w
            if k == end_k:
                eq -= w * COST_ONE_WAY  # final exit cost
                break
            rk_pct = r[k] * 100.0
            vrk = vr20_s[k] if np.isfinite(vr20_s[k]) else 1.0
            ma5_k = nav[max(0, k - 4):k + 1].mean()
            bias5 = (nav[k] / ma5_k - 1.0) * 100.0 if ma5_k > 0 else 0.0
            new_w = w
            if rule_name == "hold":
                pass
            elif rule_name == "climax3_sell50_div1_buy":
                if w > 0.6 and rk_pct >= 3.0: new_w = 0.5
                elif w < 0.9 and rk_pct <= -1.0: new_w = 1.0
            elif rule_name == "climax4_sell50_div15_buy":
                if w > 0.6 and rk_pct >= 4.0: new_w = 0.5
                elif w < 0.9 and rk_pct <= -1.5: new_w = 1.0
            elif rule_name == "climax_vol_sell50_div1_buy":
                if w > 0.6 and rk_pct >= 2.5 and vrk >= 1.8: new_w = 0.5
                elif w < 0.9 and rk_pct <= -1.0: new_w = 1.0
            elif rule_name == "bias5_sell50_ma5_buy":
                if w > 0.6 and bias5 >= 5.0: new_w = 0.5
                elif w < 0.9 and bias5 <= 0.0: new_w = 1.0
            elif rule_name == "climax3_sell50_holdcash":
                if w > 0.6 and rk_pct >= 3.0: new_w = 0.5
            elif rule_name == "split50_div1_add":
                if w < 0.9 and k <= 5 and rk_pct <= -1.0: new_w = 1.0
            elif rule_name == "split50_div1_or_d3":
                if w < 0.9 and (rk_pct <= -1.0 or k >= 3): new_w = 1.0
            if abs(new_w - w) > 1e-6:
                eq -= abs(new_w - w) * COST_ONE_WAY
                trades += 1
                w = new_w
        return (eq - 1.0) * 100.0, mdd, trades, w_sum / (end_k + 1)

    rules = [
        ("hold", "基准·买完不动"),
        ("climax3_sell50_div1_buy", "大高潮>=+3%卖半·分歧<=-1%接回"),
        ("climax4_sell50_div15_buy", "大高潮>=+4%卖半·分歧<=-1.5%接回"),
        ("climax_vol_sell50_div1_buy", "放量高潮(>=2.5%&1.8x)卖半·分歧接回"),
        ("bias5_sell50_ma5_buy", "乖离5日线>=+5%卖半·回踩5日线接回"),
        ("climax3_sell50_holdcash", "大高潮>=+3%卖半落袋(不接回)"),
        ("split50_div1_add", "首日半仓·5日内分歧<=-1%加满"),
        ("split50_div1_or_d3", "首日半仓·分歧<=-1%或D3加满"),
    ]
    out = {}
    for rn, lbl in rules:
        ret15, dd15, tr15, exp15 = run_path(rn, H - 1)
        retm, ddm, trm, expm = run_path(rn, exit_k)
        out[rn] = dict(lbl=lbl, ret15=ret15, dd15=dd15, tr15=tr15, exp15=exp15,
                       retm=retm, ddm=ddm, trm=trm, expm=expm, exit_k=exit_k)
    return out


def main():
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    c1 = ssot[ssot.c1_buy].copy().reset_index(drop=True)
    pools = json.loads(POOLS_JSON.read_text())
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    csi = load_csi300()
    all_c = sorted({c for cs in seg_to_codes.values() for c in cs})

    daily = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "open", "close", "amount", "qfq_factor"])
             .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01") & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_c)))
             .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                            pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q")])
             .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("close") / pl.col("q")).alias("ac")])
             .select(["c", "dt", "ao", "ac", "amount"]).collect(engine="streaming").to_pandas())
    po = daily.pivot_table(index="dt", columns="c", values="ao")
    pc = daily.pivot_table(index="dt", columns="c", values="ac")
    pa = daily.pivot_table(index="dt", columns="c", values="amount")
    pr = pc.pct_change(fill_method=None)
    pvr = pa / pa.rolling(20, min_periods=10).mean().shift(1)
    dts = list(pc.index); d2i = {d: i for i, d in enumerate(dts)}

    l3_r = {s: pr[[c for c in cs if c in pr.columns]].mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pr.columns for c in cs)}
    l3_oc = {s: (pc[[c for c in cs if c in pc.columns]] / po[[c for c in cs if c in po.columns]] - 1.0).mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pc.columns for c in cs)}
    l3_vr = {s: pvr[[c for c in cs if c in pvr.columns]].mean(axis=1) for s, cs in seg_to_codes.items() if any(c in pvr.columns for c in cs)}

    # 1. C1 199 tracks 15d & 2dMA5 swing-T backtest
    recs = []
    for _, r in c1.iterrows():
        bd, nm = r["buy_date"], r["l3_name_1"]
        if bd not in d2i or nm not in l3_r: continue
        bi = d2i[bd]
        if bi + 15 >= len(dts): continue
        oc0 = 1.0 + l3_oc[nm].iat[bi]
        dr = l3_r[nm].iloc[bi:bi + 15].fillna(0.0).to_numpy(float)
        vr = l3_vr[nm].iloc[bi:bi + 15].fillna(1.0).to_numpy(float)
        co, c15 = csi.get(bd, (np.nan, np.nan))[0], csi.get(dts[bi + 14], (np.nan, np.nan))[1]
        cr15 = (c15 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c15) else np.nan
        res = sim_track_rules([oc0], dr, vr, cr15, H=15)
        ek = res["hold"]["exit_k"]
        cm = csi.get(dts[bi + ek], (np.nan, np.nan))[1]
        crm = (cm / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(cm) else np.nan
        for rn, v in res.items():
            recs.append(dict(yr=bd[:4], rn=rn, lbl=v["lbl"], ret15=v["ret15"], ex15=v["ret15"] - cr15, dd15=v["dd15"],
                             tr15=v["tr15"], exp15=v["exp15"], retm=v["retm"], exm=v["retm"] - crm, ddm=v["ddm"], trm=v["trm"]))
    df_t = pd.DataFrame(recs)
    base15 = df_t[df_t.rn == "hold"].set_index(df_t[df_t.rn == "hold"].index)["ret15"].mean()
    print(f"=== [1] 全行业 C1 能买日 (n={df_t[df_t.rn=='hold'].shape[0]}) 持有期内「大高潮卖半 + 大分歧接回」做 T 实测 (含每次调仓单边 60bps 真实摩擦) ===")
    print("  -- 口径 A：持有 15 天完整波段 --")
    for rn in df_t["rn"].unique():
        g = df_t[df_t.rn == rn]; g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        b25 = df_t[(df_t.rn == "hold") & (df_t.yr == "2025")].ret15.mean()
        b26 = df_t[(df_t.rn == "hold") & (df_t.yr == "2026")].ret15.mean()
        calmar = g.ret15.mean() / abs(g.dd15.mean()) if g.dd15.mean() < 0 else 0
        print(f"  {g.lbl.iloc[0]:30} | 净收益={g.ret15.mean():+5.2f}%(比不动{g.ret15.mean()-base15:+5.2f}%,净超300 {g.ex15.mean():+5.2f}%) | 均回撤={g.dd15.mean():+5.2f}% 收益回撤比={calmar:.2f} | 仓位={g.exp15.mean()*100:4.0f}% 调仓={g.tr15.mean():.1f}次 | [25差:{g25.ret15.mean()-b25:+5.2f} 26差:{g26.ret15.mean()-b26:+5.2f}]")

    basem = df_t[df_t.rn == "hold"]["retm"].mean()
    print("\n  -- 口径 B：连破 5 日线 2 天止盈退出 --")
    for rn in df_t["rn"].unique():
        g = df_t[df_t.rn == rn]; g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        b25 = df_t[(df_t.rn == "hold") & (df_t.yr == "2025")].retm.mean()
        b26 = df_t[(df_t.rn == "hold") & (df_t.yr == "2026")].retm.mean()
        calmar = g.retm.mean() / abs(g.ddm.mean()) if g.ddm.mean() < 0 else 0
        print(f"  {g.lbl.iloc[0]:30} | 净收益={g.retm.mean():+5.2f}%(比不动{g.retm.mean()-basem:+5.2f}%,净超300 {g.exm.mean():+5.2f}%) | 均回撤={g.ddm.mean():+5.2f}% 收益回撤比={calmar:.2f} | [25差:{g25.retm.mean()-b25:+5.2f} 26差:{g26.retm.mean()-b26:+5.2f}]")

    # 2. Stock-level T-trading inside C1 tracks (individual stocks have higher volatility: +7% climax sell half / -2% divergence buy back!)
    s_recs = []
    for _, r in c1.iterrows():
        bd, nm = r["buy_date"], r["l3_name_1"]
        if bd not in d2i: continue
        bi = d2i[bd]
        if bi + 15 >= len(dts): continue
        co, c15 = csi.get(bd, (np.nan, np.nan))[0], csi.get(dts[bi + 14], (np.nan, np.nan))[1]
        cr15 = (c15 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c15) else np.nan
        for c in seg_to_codes.get(nm, []):
            if c not in pc.columns: continue
            o0 = po.iat[bi, po.columns.get_loc(c)]; c0 = pc.iat[bi, pc.columns.get_loc(c)]
            if not (np.isfinite(o0) and o0 > 0 and np.isfinite(c0) and c0 > 0): continue
            dr = pr[c].iloc[bi:bi + 15].fillna(0.0).to_numpy(float)
            dr[0] = c0 / o0 - 1.0
            nav = np.cumprod(1.0 + dr)
            for rn, lbl in [
                ("s_hold", "个股买完不动(15d)"),
                ("s_hi7_lo2", "个股单日>=+7%卖半·单日<=-2%接回"),
                ("s_bias8_ma5", "个股乖离5日线>=+8%卖半·回踩5日线接回"),
                ("s_hi7_cash", "个股单日>=+7%卖半落袋(不接回)"),
                ("s_split_lo2", "个股首日半仓·5日内单日<=-2%加满"),
            ]:
                w = 0.5 if rn == "s_split_lo2" else 1.0
                eq = 1.0 - w * COST_ONE_WAY; pk = eq; mdd = 0.0; tr = 0
                for k in range(15):
                    eq *= (1.0 + w * dr[k])
                    if eq > pk: pk = eq
                    dd = (eq / pk - 1.0) * 100.0
                    if dd < mdd: mdd = dd
                    if k == 14: eq -= w * COST_ONE_WAY; break
                    rkp = dr[k] * 100.0
                    ma5 = nav[max(0, k - 4):k + 1].mean()
                    b5 = (nav[k] / ma5 - 1.0) * 100.0 if ma5 > 0 else 0.0
                    nw = w
                    if rn == "s_hi7_lo2":
                        if w > 0.6 and rkp >= 7.0: nw = 0.5
                        elif w < 0.9 and rkp <= -2.0: nw = 1.0
                    elif rn == "s_bias8_ma5":
                        if w > 0.6 and b5 >= 8.0: nw = 0.5
                        elif w < 0.9 and b5 <= 0.0: nw = 1.0
                    elif rn == "s_hi7_cash":
                        if w > 0.6 and rkp >= 7.0: nw = 0.5
                    elif rn == "s_split_lo2":
                        if w < 0.9 and k <= 5 and rkp <= -2.0: nw = 1.0
                    if abs(nw - w) > 1e-6:
                        eq -= abs(nw - w) * COST_ONE_WAY; tr += 1; w = nw
                s_recs.append(dict(yr=bd[:4], rn=rn, lbl=lbl, ret=(eq - 1) * 100, ex=(eq - 1) * 100 - cr15, dd=mdd, tr=tr))
    sdf = pd.DataFrame(s_recs)
    sb = sdf[sdf.rn == "s_hold"].ret.mean()
    print(f"\n=== [2] 个股级 15 天波段做 T 实测 (n={sdf[sdf.rn=='s_hold'].shape[0]} 股次，含每次调仓单边 60bps) ===")
    for rn in sdf["rn"].unique():
        g = sdf[sdf.rn == rn]; g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        b25 = sdf[(sdf.rn == "s_hold") & (sdf.yr == "2025")].ret.mean()
        b26 = sdf[(sdf.rn == "s_hold") & (sdf.yr == "2026")].ret.mean()
        calmar = g.ret.mean() / abs(g.dd.mean()) if g.dd.mean() < 0 else 0
        print(f"  {g.lbl.iloc[0]:30} | 净收益={g.ret.mean():+5.2f}%(比不动{g.ret.mean()-sb:+5.2f}%,净超300 {g.ex.mean():+5.2f}%) | 均回撤={g.dd.mean():+5.2f}% 收益回撤比={calmar:.2f} | 调仓={g.tr.mean():.1f}次 | [25差:{g25.ret.mean()-b25:+5.2f} 26差:{g26.ret.mean()-b26:+5.2f}]")

    # 3. Rare Earth & Strategic Metals (90 waves) cycle T-trading!
    wre = pd.read_parquet(WAVES_RE)
    re_recs = []
    for (seg, bd), g in wre.groupby(["seg", "bd"]):
        if bd not in d2i or seg not in l3_r: continue
        bi = d2i[bd]
        if bi + 15 >= len(dts): continue
        oc0 = 1.0 + l3_oc[seg].iat[bi]
        dr = l3_r[seg].iloc[bi:bi + 15].fillna(0.0).to_numpy(float)
        vr = l3_vr[seg].iloc[bi:bi + 15].fillna(1.0).to_numpy(float)
        co, c15 = csi.get(bd, (np.nan, np.nan))[0], csi.get(dts[bi + 14], (np.nan, np.nan))[1]
        cr15 = (c15 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c15) else np.nan
        res = sim_track_rules([oc0], dr, vr, cr15, H=15)
        for rn, v in res.items():
            re_recs.append(dict(seg=seg, yr=bd[:4], rn=rn, lbl=v["lbl"], ret15=v["ret15"], ex15=v["ret15"] - cr15, dd15=v["dd15"]))
    rdf = pd.DataFrame(re_recs)
    rb = rdf[rdf.rn == "hold"].ret15.mean()
    print(f"\n=== [3] 稀土永磁与战略小金属 (90 波次) 15 天波段做 T 实测 ===")
    for rn in rdf["rn"].unique():
        g = rdf[rdf.rn == rn]; gnd = g[g.seg == "钕铁硼稀土永磁材料"]
        bnd = rdf[(rdf.rn == "hold") & (rdf.seg == "钕铁硼稀土永磁材料")].ret15.mean()
        print(f"  {g.lbl.iloc[0]:30} | 全L1净收益={g.ret15.mean():+5.2f}%(比不动{g.ret15.mean()-rb:+5.2f}%,均回撤{g.dd15.mean():+5.2f}%) | 仅钕铁硼={gnd.ret15.mean():+5.2f}%(比不动{gnd.ret15.mean()-bnd:+5.2f}%,回撤{gnd.dd15.mean():+5.2f}%)")


if __name__ == "__main__":
    main()
