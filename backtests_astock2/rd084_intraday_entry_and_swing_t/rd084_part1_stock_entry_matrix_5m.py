#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD084 Part 1: Individual-stock 2Y 5m intraday matrix across (open_gap x fmcap x amt20 x prior_pos):
(1) Reverse-drop trap forensic audit (sector UP, stock DOWN);
(2) Optimal intraday entry timing per (fmcap x open_gap) cell (09:30 / 09:35 / 09:45 / 10:00 / VWAP / dip -1/-2/-3% / 50%+50% split / 14:30)."""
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
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
SHARDS_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
OUT_DIR = Path(__file__).resolve().parent
COST = 1.20


def main():
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    c1 = ssot[ssot.c1_buy].copy().reset_index(drop=True)
    pools = json.loads(POOLS_JSON.read_text())
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    csi = load_csi300()

    # Map buy_date -> codes
    need_by_code: dict[str, set[str]] = {}
    all_codes: set[str] = set()
    for _, r in c1.iterrows():
        cs = seg_to_codes.get(r["l3_name_1"], [])
        for c in cs:
            all_codes.add(c)
            need_by_code.setdefault(c, set()).add(r["buy_date"])

    # Daily prices + PIT SFC snapshot
    daily = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "open", "high", "low", "close", "amount", "qfq_factor"])
             .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01") & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(list(all_codes))))
             .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                            pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q")])
             .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("high") / pl.col("q")).alias("ah"),
                            (pl.col("low") / pl.col("q")).alias("al"), (pl.col("close") / pl.col("q")).alias("ac")])
             .select(["c", "dt", "ao", "ah", "al", "ac", "amount"]).collect(engine="streaming").to_pandas())
    po = daily.pivot_table(index="dt", columns="c", values="ao")
    pc = daily.pivot_table(index="dt", columns="c", values="ac")
    ph = daily.pivot_table(index="dt", columns="c", values="ah")
    plm = daily.pivot_table(index="dt", columns="c", values="al")
    pa = daily.pivot_table(index="dt", columns="c", values="amount")
    pr = pc.pct_change(fill_method=None) * 100.0
    r20_m = (pc / pc.shift(20) - 1.0) * 100.0
    r120_m = (pc / pc.shift(120) - 1.0) * 100.0
    vr5_m = pa.rolling(5, min_periods=3).mean() / pa.rolling(20, min_periods=10).mean()
    dts = list(pc.index); d2i = {d: i for i, d in enumerate(dts)}

    sfc = (pl.scan_parquet(SFC_PQ).select(["date", "code6", "is_st", "real_free_mcap_yi", "amt_20d_mean"])
           .filter((pl.col("code6").is_in(list(all_codes))) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-20"))
           .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
           .collect(engine="streaming").to_pandas())
    sfc_idx = sfc.drop_duplicates(["dt", "code6"], keep="last").set_index(["dt", "code6"])

    # Load 5m intraday ratios for every (c, bd)
    intra: dict[tuple[str, str], dict[str, float]] = {}
    for c, bds in need_by_code.items():
        fp = SHARDS_DIR / f"{c}.parquet"
        if not fp.exists(): continue
        try:
            df5 = (pl.scan_parquet(fp).select(["date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
                   .filter(pl.col("date").is_in(list(bds))).collect(engine="streaming").to_pandas())
        except Exception:
            continue
        if df5.empty: continue
        for bd, g in df5.groupby("date"):
            g = g.sort_values("hhmm_int")
            o0 = float(g["open"].iloc[0])
            if not np.isfinite(o0) or o0 <= 0: continue
            m: dict[str, float] = {}
            for hh_i, hh_s in [(935, "0935"), (945, "0945"), (1000, "1000"), (1030, "1030"), (1430, "1430")]:
                sub = g[g["hhmm_int"] == hh_i]
                if len(sub): m[hh_s] = float(sub["close"].iloc[0]) / o0
            m["close"] = float(g["close"].iloc[-1]) / o0
            # Running VWAP & first dip to VWAP after 09:35 (strictly intraday executable)
            cum_a = g["amount"].cumsum().to_numpy(float)
            cum_v = g["volume"].cumsum().to_numpy(float)
            vwap_arr = np.where(cum_v > 0, cum_a / cum_v, g["close"].to_numpy(float))
            # Check if stock price scale matches (amount/volume vs raw price)
            if abs(vwap_arr[0] / o0 - 1.0) > 0.25:
                # amount in yuan, volume in hands (x100)
                vwap_arr = np.where(cum_v > 0, cum_a / (cum_v * 100.0), g["close"].to_numpy(float))
            m["am_vwap"] = float(vwap_arr[min(23, len(vwap_arr) - 1)]) / o0
            # First bar >= 09:40 where low <= running VWAP
            lows = g["low"].to_numpy(float); hhs = g["hhmm_int"].to_numpy(int)
            vw_hit = np.where((hhs >= 940) & (lows <= vwap_arr))[0]
            m["hit_vwap"] = float(vwap_arr[vw_hit[0]]) / o0 if len(vw_hit) else m["close"]
            # Dip -1%, -2%, -3% below open (if hit -> buy at that level; else fallback to 14:30/close)
            for dk, dv in [("d1", 0.99), ("d2", 0.98), ("d3", 0.97)]:
                hit = g[g["low"] <= o0 * dv]
                m[f"{dk}_fb"] = dv if len(hit) else m.get("1430", m["close"])
                m[f"{dk}_only"] = dv if len(hit) else np.nan
            # 50% at 09:30 open + 50% at dip -2% (else 14:30)
            m["split_d2"] = 0.5 * 1.0 + 0.5 * m["d2_fb"]
            m["split_1000"] = 0.5 * 1.0 + 0.5 * m.get("1000", m["close"])
            m["split_1430"] = 0.5 * 1.0 + 0.5 * m.get("1430", m["close"])
            intra[(c, bd)] = m

    # Build individual stock-day table
    rows = []
    for _, r in c1.iterrows():
        td, bd, nm = r["trade_date"], r["buy_date"], r["l3_name_1"]
        if td not in d2i or bd not in d2i: continue
        ti, bi = d2i[td], d2i[bd]
        if bi + 10 >= len(dts): continue
        e5, e10 = dts[bi + 4], dts[bi + 9]
        co, c5, c10 = csi.get(bd, (np.nan, np.nan))[0], csi.get(e5, (np.nan, np.nan))[1], csi.get(e10, (np.nan, np.nan))[1]
        cr5 = (c5 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c5) else np.nan
        cr10 = (c10 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c10) else np.nan
        cs = [c for c in seg_to_codes.get(nm, []) if (c, bd) in intra and c in pc.columns]
        if len(cs) < 4: continue
        # Track open->close D1 & D5 return (equal weight across buyable stocks)
        s_rows = []
        for c in cs:
            p0, o1 = pc.at[td, c], po.at[bd, c]
            c1p, c5p, c10p = pc.at[bd, c], pc.at[e5, c], pc.at[e10, c]
            if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0 and np.isfinite(c1p) and np.isfinite(c5p) and np.isfinite(c10p)): continue
            gap = (o1 / p0 - 1) * 100
            lim = 19.5 if c.startswith(("30", "68")) else 9.5
            if gap >= lim and ph.at[bd, c] == plm.at[bd, c]: continue
            if (td, c) in sfc_idx.index:
                sr = sfc_idx.loc[(td, c)]
                if bool(sr["is_st"]): continue
                fm = float(sr["real_free_mcap_yi"]) if pd.notna(sr["real_free_mcap_yi"]) else np.nan
                a20 = float(sr["amt_20d_mean"]) if pd.notna(sr["amt_20d_mean"]) else np.nan
            else:
                fm, a20 = np.nan, np.nan
            im = intra[(c, bd)]
            rec = dict(
                yr=bd[:4], bd=bd, seg=nm, code=c, is20=c.startswith(("30", "68")),
                gap=gap, fm=fm, a20=a20,
                t0_ret=float(pr.at[td, c]) if pd.notna(pr.at[td, c]) else np.nan,
                r20=float(r20_m.at[td, c]) if pd.notna(r20_m.at[td, c]) else np.nan,
                r120=float(r120_m.at[td, c]) if pd.notna(r120_m.at[td, c]) else np.nan,
                vr5=float(vr5_m.at[td, c]) if pd.notna(vr5_m.at[td, c]) else np.nan,
                day_chg=(c1p / p0 - 1) * 100,
                open_d1=(c1p / o1 - 1) * 100, open_d5=(c5p / o1 - 1) * 100, open_d10=(c10p / o1 - 1) * 100,
                cr5=cr5, cr10=cr10,
            )
            for k in ("0935", "0945", "1000", "1030", "1430", "close", "hit_vwap", "d1_fb", "d2_fb", "d3_fb", "split_d2", "split_1000", "split_1430"):
                rat = im.get(k, np.nan)
                if np.isfinite(rat) and rat > 0:
                    ep = o1 * rat
                    rec[f"{k}_d1"] = (c1p / ep - 1) * 100
                    rec[f"{k}_d5"] = (c5p / ep - 1) * 100
                    rec[f"{k}_d10"] = (c10p / ep - 1) * 100
                else:
                    rec[f"{k}_d1"] = rec[f"{k}_d5"] = rec[f"{k}_d10"] = np.nan
            s_rows.append(rec)
        if len(s_rows) < 4: continue
        sdf = pd.DataFrame(s_rows)
        sdf["trk_day_chg"] = sdf["day_chg"].mean()
        sdf["trk_d1"] = sdf["open_d1"].mean()
        sdf["trk_d5"] = sdf["open_d5"].mean()
        sdf["trk_d10"] = sdf["open_d10"].mean()
        sdf["d1_ex"] = sdf["open_d1"] - sdf["trk_d1"]
        sdf["d5_ex"] = sdf["open_d5"] - sdf["trk_d5"]
        sdf["d10_ex"] = sdf["open_d10"] - sdf["trk_d10"]
        rows.append(sdf)

    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(OUT_DIR / "rd084_stock_5m_matrix_2y.parquet", index=False)
    print(f"=== [1] 全行业 193 笔 C1 个股级样本 (n={len(df)} 股日)：什么特征最容易「板块上涨但个股反而下跌」？ ===")
    up_trk = df[df.trk_day_chg >= 0.5].copy()  # 板块收涨 >= +0.5% 的日子
    up_trk["rev_drop_day"] = up_trk["day_chg"] < 0  # 板块涨但个股收绿
    up_trk["rev_drop_o2c"] = up_trk["open_d1"] <= -2.0  # 板块涨但开盘买入首日亏>=2%
    print(f"  板块收涨日基准 (n={len(up_trk)}): 个股逆势收绿率={up_trk.rev_drop_day.mean()*100:.1f}%, 开买首日大面(<=-2%)率={up_trk.rev_drop_o2c.mean()*100:.1f}%, 首日开买={up_trk.open_d1.mean():+.2f}%")

    print("\n  -- (A) 自由流通市值 x 个股竞价高开 交叉表 (全量 n=%d) --" % len(df))
    for fm_lbl, fm_m in [("小盘(<40亿)", df.fm < 40), ("中盘(40至120亿)", (df.fm >= 40) & (df.fm < 120)), ("大盘(>=120亿)", df.fm >= 120)]:
        for g_lbl, g_m in [("低开(<0%)", df.gap < 0), ("温和(0至2%)", (df.gap >= 0) & (df.gap < 2)), ("高开(2至4%)", (df.gap >= 2) & (df.gap < 4)), ("爆高开(>=4%)", df.gap >= 4)]:
            g = df[fm_m & g_m]
            if len(g) < 12: continue
            gu = up_trk[up_trk.index.isin(g.index)]
            rdrop = gu.rev_drop_o2c.mean() * 100 if len(gu) else np.nan
            g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
            best_k, best_diff = "open", 0.0
            for k in ("0935", "0945", "1000", "1430", "hit_vwap", "d2_fb", "split_d2"):
                dif = (g[f"{k}_d5"] - g["open_d5"]).mean()
                if dif > best_diff:
                    best_k, best_diff = k, dif
            print(f"  {fm_lbl:12} x {g_lbl:10} n={len(g):3d} | D1={g.open_d1.mean():+5.2f}%(超池{g.d1_ex.mean():+5.2f}%) D5={g.open_d5.mean():+5.2f}%(超池{g.d5_ex.mean():+5.2f}%) D10超池={g.d10_ex.mean():+5.2f}% [25:{g25.d5_ex.mean():+5.2f} 26:{g26.d5_ex.mean():+5.2f}] | 板块涨但开买亏>=2%率={rdrop:4.0f}% | 盘中最佳:{best_k}({best_diff:+.2f}%)")

    print("\n  -- (B) 20日均额 x 个股竞价高开 交叉表 --")
    for a_lbl, a_m in [("小额(<2亿)", df.a20 < 2), ("中额(2至8亿)", (df.a20 >= 2) & (df.a20 < 8)), ("大额(>=8亿)", df.a20 >= 8)]:
        for g_lbl, g_m in [("低开/温和(<2%)", df.gap < 2), ("高开(>=2%)", df.gap >= 2)]:
            g = df[a_m & g_m]
            if len(g) < 12: continue
            g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
            d2_adv = (g["d2_fb_d5"] - g["open_d5"]).mean()
            print(f"  {a_lbl:11} x {g_lbl:12} n={len(g):4d} | D1={g.open_d1.mean():+5.2f}%(超池{g.d1_ex.mean():+5.2f}%) D5超池={g.d5_ex.mean():+5.2f}% D10超池={g.d10_ex.mean():+5.2f}% [25:{g25.d5_ex.mean():+5.2f} 26:{g26.d5_ex.mean():+5.2f}] | 回踩-2%较开买:{d2_adv:+.2f}%")

    print("\n=== [2] 个股爆高开 (>=+3%) 到底盘中怎么买最好？(按大盘 vs 中小盘拆开看！) ===")
    for lbl, sub in [
        ("高开>=+3% 全量个股", df[df.gap >= 3.0]),
        ("高开>=+3% 且大盘(>=100亿，如今日金力)", df[(df.gap >= 3.0) & (df.fm >= 100)]),
        ("高开>=+3% 且中小盘(<80亿，如今日中科磁业)", df[(df.gap >= 3.0) & (df.fm < 80)]),
        ("低开/温和(<+2%) 全量个股", df[df.gap < 2.0]),
    ]:
        print(f"\n  -- {lbl} (n={len(sub)}) --")
        for k, knm in [
            ("open", "09:30 开盘买"), ("0935", "09:35 等5分"), ("0945", "09:45 等15分"), ("1000", "10:00 等30分"),
            ("1430", "14:30 尾盘买"), ("hit_vwap", "回踩均价线VWAP买"), ("d1_fb", "回踩-1%(没给14:30)"),
            ("d2_fb", "回踩-2%(没给14:30)"), ("d3_fb", "回踩-3%(没给14:30)"), ("split_d2", "开盘半仓+回踩-2%半仓"),
        ]:
            d1c, d5c, d10c = ("open_d1", "open_d5", "open_d10") if k == "open" else (f"{k}_d1", f"{k}_d5", f"{k}_d10")
            g = sub.dropna(subset=[d5c])
            if len(g) < 5: continue
            g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
            diff5 = (g[d5c] - g["open_d5"]).mean()
            d25 = (g25[d5c] - g25["open_d5"]).mean() if len(g25) else np.nan
            d26 = (g26[d5c] - g26["open_d5"]).mean() if len(g26) else np.nan
            net5 = (g[d5c] - COST - g["cr5"]).mean()
            net10 = (g[d10c] - COST - g["cr10"]).mean()
            print(f"    {knm:20} | D1={g[d1c].mean():+5.2f}% | D5={g[d5c].mean():+5.2f}%(较开买{diff5:+5.2f}%,净超300 {net5:+5.2f}%) | D10净超300 {net10:+5.2f}% | [25优:{d25:+5.2f} 26优:{d26:+5.2f}]")


if __name__ == "__main__":
    main()
