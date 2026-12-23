#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD083 Part 3: 2-Year 5-Minute Intraday Backtest of HOW TO BUY ON DAY 1 for C1 & S-tier high-open tracks.
Compares 09:30 Open vs 09:35 / 09:45 / 10:00 / 10:30 / 14:30 / 14:55 Close vs Dip-below-open(-1%/-2%) vs T+1 Open."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300, DAILY_PQ

RICH_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
SHARDS_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
COST = 1.20


def reconstruct_v2(df: pd.DataFrame) -> pd.Series:
    strong = (df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)
    bw = df["bowley"].fillna(0.0)
    mc = df["mcap_gap_ex"].fillna(0.0) if "mcap_gap_ex" in df.columns else pd.Series(0.0, index=df.index)
    t0s = df["t0_std"].fillna(0.0) if "t0_std" in df.columns else pd.Series(0.0, index=df.index)
    lu = df["t0_lu_cnt"].fillna(0).astype(int) if "t0_lu_cnt" in df.columns else pd.Series(0, index=df.index)
    lum = df["lu_med_gap"].fillna(0.0) if "lu_med_gap" in df.columns else pd.Series(0.0, index=df.index)
    r20 = df["track_r20_prev"].fillna(0.0) if "track_r20_prev" in df.columns else pd.Series(0.0, index=df.index)
    c_dead = (lu >= 4) & (lum < 2.0)
    c_soft = (lu >= 4) & (lum >= 2.0)
    p1 = np.where(strong, 2.0, -1.0)
    p2 = np.where(bw >= 0.25, 2.0, np.where(bw > -0.15, 0.5, -1.5))
    p3 = np.where(mc <= -0.30, 1.5, np.where(np.abs(mc) < 0.15, -1.0, 0.0))
    p4 = np.where(t0s >= 3.5, 1.0, 0.0)
    p5 = np.where(c_dead, -2.5, np.where(c_soft, -0.5, np.where(lu.isin([1, 2]), 0.5, 0.0)))
    p6 = np.where(r20 <= 5.0, 1.0, np.where(r20 >= 18.0, -1.0, 0.0))
    return pd.Series(p1 + p2 + p3 + p4 + p5 + p6, index=df.index)


def main():
    rich = pd.read_parquet(RICH_PQ)
    ssot = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet")[["buy_date", "l3_name_1"]].drop_duplicates("buy_date")
    if "l3_name_1" not in rich.columns:
        rich = rich.merge(ssot, on="buy_date", how="left")
    rich["c1_buy"] = rich["c1_buy"].fillna(False).astype(bool)
    rich["v2_score"] = reconstruct_v2(rich)
    c1 = rich[rich["c1_buy"]].copy().reset_index(drop=True)

    # First show exact high-open breakdown of ALL C1 buys & S-tier buys
    print("=== [1] 近 2 年 C1 能买日 (n=%d) 与 S档 (n=%d) 按竞价超大盘(mean_ex) 分桶实测 ===" % (len(c1), (c1.v2_score >= 2.5).sum()))
    for sub_nm, sub in [("全部C1能买", c1), ("仅S档(V2>=2.5)", c1[c1.v2_score >= 2.5])]:
        print(f"  -- {sub_nm} --")
        for lbl, m in [
            ("低开(<0%)", sub.mean_ex < 0),
            ("温和(0至+1.0%)", (sub.mean_ex >= 0) & (sub.mean_ex < 1.0)),
            ("中高开(+1.0至+2.0%)", (sub.mean_ex >= 1.0) & (sub.mean_ex < 2.0)),
            ("爆高开(+2.0至+3.0%)", (sub.mean_ex >= 2.0) & (sub.mean_ex < 3.0)),
            ("极端高开(>=+3.0%)", sub.mean_ex >= 3.0),
        ]:
            g = sub[m]
            if len(g) == 0: continue
            d1_green = (g.d1 < 0).mean() * 100
            w5 = (g.d5 > 0).mean() * 100
            print(f"    {lbl:18} n={len(g):3d} | D1={g.d1.mean():+5.2f}%(首日绿{d1_green:3.0f}%) | D5={g.d5.mean():+5.2f}%(净超300 {(g.d5_ex300-COST).mean():+5.2f}%,胜{w5:3.0f}%) | D10={g.d10.mean():+5.2f}%(净超300 {(g.d10_ex300-COST).mean():+5.2f}%) | DD15={g.dd15.mean():+5.2f}%")

    # Now inspect 5m intraday shard schema and load 5m bars ONLY for C1 buy dates!
    pools = json.loads(POOLS_JSON.read_text())
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    csi = load_csi300()

    # Map each buy_date -> needed codes
    bd_codes = {}
    all_codes = set()
    for _, r in c1.iterrows():
        cs = seg_to_codes.get(r["l3_name_1"], [])
        if cs:
            bd_codes[r["buy_date"]] = (r["l3_name_1"], cs)
            all_codes.update(cs)

    # Check 5m shard columns from one shard
    sample_f = next((SHARDS_DIR / f"{c}.parquet" for c in all_codes if (SHARDS_DIR / f"{c}.parquet").exists()), None)
    if sample_f is None:
        print("No 5m shards found!")
        return
    scols = pl.scan_parquet(sample_f).collect_schema().names()

    # Load daily close for D5 / D10 forward returns from a_daily
    daily = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "open", "close", "qfq_factor"])
             .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-20") & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(list(all_codes))))
             .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                            pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q")])
             .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("close") / pl.col("q")).alias("ac")])
             .select(["c", "dt", "open", "close", "ao", "ac"]).collect(engine="streaming").to_pandas())
    pc_adj = daily.pivot_table(index="dt", columns="c", values="ac")
    po_adj = daily.pivot_table(index="dt", columns="c", values="ao")
    po_raw = daily.pivot_table(index="dt", columns="c", values="open")
    pc_raw = daily.pivot_table(index="dt", columns="c", values="close")
    dts = list(pc_adj.index); d2i = {d: i for i, d in enumerate(dts)}

    # Load 5m bars for needed (code, buy_date) pairs
    need_by_code: dict[str, set[str]] = {}
    for bd, (_, cs) in bd_codes.items():
        for c in cs:
            need_by_code.setdefault(c, set()).add(bd)

    # Extract intraday price ratios relative to day's 09:30 open for each (c, bd)
    # Ratios: p_0935, p_0945, p_1000, p_1030, p_1130, p_1430, p_close, low_am (min low <=11:30), vwap_0935_1000
    intra: dict[tuple[str, str], dict[str, float]] = {}
    for c, bds in need_by_code.items():
        fp = SHARDS_DIR / f"{c}.parquet"
        if not fp.exists(): continue
        try:
            df5 = (pl.scan_parquet(fp)
                   .select(["date", "hhmm_int", "open", "low", "close"])
                   .filter(pl.col("date").is_in(list(bds)))
                   .collect(engine="streaming").to_pandas())
        except Exception:
            continue
        if df5.empty: continue
        for bd, g in df5.groupby("date"):
            g = g.sort_values("hhmm_int")
            o0 = float(g["open"].iloc[0])
            if not np.isfinite(o0) or o0 <= 0: continue
            m = {}
            for hh_i, hh_s in [(935, "09:35"), (945, "09:45"), (1000, "10:00"), (1030, "10:30"), (1130, "11:30"), (1430, "14:30"), (1500, "15:00")]:
                sub = g[g["hhmm_int"] == hh_i]
                if len(sub):
                    m[hh_s] = float(sub["close"].iloc[0]) / o0
            m["close"] = float(g["close"].iloc[-1]) / o0
            am = g[g["hhmm_int"] <= 1130]
            m["am_low"] = float(am["low"].min()) / o0 if len(am) else 1.0
            m["day_low"] = float(g["low"].min()) / o0
            for dip_k, dip_v in [("dip1", 0.99), ("dip2", 0.98)]:
                hit = g[g["low"] <= o0 * dip_v]
                m[dip_k] = dip_v if len(hit) else np.nan
            intra[(c, bd)] = m

    # Evaluate entry timing strategies on: (a) ALL C1 buys, (b) High-open C1 (mean_ex >= +1.5%), (c) High-open S-tier (v2>=2.5 & mean_ex >= +1.5%)
    records = []
    for _, r in c1.iterrows():
        bd, nm = r["buy_date"], r["l3_name_1"]
        if bd not in d2i: continue
        bi = d2i[bd]
        if bi + 10 >= len(dts): continue
        cs = [c for c in seg_to_codes.get(nm, []) if (c, bd) in intra and c in pc_adj.columns]
        if len(cs) < 3: continue
        e5, e10 = dts[bi + 4], dts[bi + 9]
        co, c5, c10 = csi.get(bd, (np.nan, np.nan))[0], csi.get(e5, (np.nan, np.nan))[1], csi.get(e10, (np.nan, np.nan))[1]
        cr5 = (c5 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c5) else np.nan
        cr10 = (c10 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c10) else np.nan

        # Compute track average return under each entry timing!
        ent_r5 = {k: [] for k in ("open", "09:35", "09:45", "10:00", "10:30", "14:30", "close", "dip1_else_close", "dip2_else_close", "dip1_only", "t1_open")}
        ent_r10 = {k: [] for k in ent_r5}
        ent_d1 = {k: [] for k in ent_r5}
        for c in cs:
            o_adj = po_adj.at[bd, c]; c_adj1 = pc_adj.at[bd, c]; c_adj5 = pc_adj.at[e5, c]; c_adj10 = pc_adj.at[e10, c]
            o_t1 = po_adj.at[dts[bi + 1], c]
            if not (np.isfinite(o_adj) and o_adj > 0 and np.isfinite(c_adj5) and np.isfinite(c_adj10) and np.isfinite(o_t1) and o_t1 > 0): continue
            im = intra[(c, bd)]
            ratios = {
                "open": 1.0,
                "09:35": im.get("09:35", np.nan), "09:45": im.get("09:45", np.nan),
                "10:00": im.get("10:00", np.nan), "10:30": im.get("10:30", np.nan),
                "14:30": im.get("14:30", np.nan), "close": im.get("close", np.nan),
                "dip1_else_close": im["dip1"] if np.isfinite(im["dip1"]) else im.get("close", np.nan),
                "dip2_else_close": im["dip2"] if np.isfinite(im["dip2"]) else im.get("close", np.nan),
                "dip1_only": im["dip1"],
                "t1_open": o_t1 / o_adj,
            }
            for k, rat in ratios.items():
                if not (np.isfinite(rat) and rat > 0): continue
                ep = o_adj * rat
                ent_d1[k].append((c_adj1 / ep - 1) * 100)
                ent_r5[k].append((c_adj5 / ep - 1) * 100)
                ent_r10[k].append((c_adj10 / ep - 1) * 100)
        row = {"bd": bd, "yr": bd[:4], "mean_ex": float(r["mean_ex"]), "v2": float(r["v2_score"]), "cr5": cr5, "cr10": cr10}
        for k in ent_r5:
            row[f"{k}_d1"] = float(np.mean(ent_d1[k])) if ent_d1[k] else np.nan
            row[f"{k}_d5"] = float(np.mean(ent_r5[k])) if ent_r5[k] else np.nan
            row[f"{k}_d10"] = float(np.mean(ent_r10[k])) if ent_r10[k] else np.nan
        records.append(row)

    edf = pd.DataFrame(records)
    print(f"\n=== [2] 2Y 5 分钟分时实测：首日到底什么时候买最划算？(5m 完整匹配 n={len(edf)}) ===")
    for grp_nm, sub in [
        ("高开赛道 (超大盘 >= +1.5%)", edf[edf.mean_ex >= 1.5]),
        ("爆高开赛道 (超大盘 >= +2.0%)", edf[edf.mean_ex >= 2.0]),
        ("温和/低开赛道 (超大盘 < +1.5%)", edf[edf.mean_ex < 1.5]),
        ("全量 C1 能买日", edf),
    ]:
        print(f"\n  -- {grp_nm} (n={len(sub)}) --")
        base5, base10 = sub["open_d5"].mean(), sub["open_d10"].mean()
        for k, lbl in [
            ("open", "09:30 开盘直接买"),
            ("09:35", "09:35 等5分钟买"),
            ("09:45", "09:45 等15分钟买"),
            ("10:00", "10:00 等30分钟买"),
            ("10:30", "10:30 等1小时买"),
            ("14:30", "14:30 尾盘半小时买"),
            ("close", "15:00 收盘买"),
            ("dip1_else_close", "回踩开盘-1%买(没给尾盘买)"),
            ("dip2_else_close", "回踩开盘-2%买(没给尾盘买)"),
            ("dip1_only", "只等回踩-1%(没给放弃)"),
            ("t1_open", "首日不买·次日开盘买"),
        ]:
            g = sub.dropna(subset=[f"{k}_d5"])
            if len(g) == 0: continue
            d1m = g[f"{k}_d1"].mean()
            d5m = g[f"{k}_d5"].mean()
            d10m = g[f"{k}_d10"].mean()
            net5 = (g[f"{k}_d5"] - COST - g["cr5"]).mean()
            net10 = (g[f"{k}_d10"] - COST - g["cr10"]).mean()
            w5 = (g[f"{k}_d5"] > 0).mean() * 100
            g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
            diff5 = d5m - g["open_d5"].mean()
            d25 = (g25[f"{k}_d5"] - g25["open_d5"]).mean() if len(g25) else np.nan
            d26 = (g26[f"{k}_d5"] - g26["open_d5"]).mean() if len(g26) else np.nan
            print(f"    {lbl:22} 成交{len(g):3d}/{len(sub):3d} | D1={d1m:+5.2f}% | D5={d5m:+5.2f}%(比开买{diff5:+5.2f}%,净超300 {net5:+5.2f}%,胜{w5:3.0f}%) | D10={d10m:+5.2f}%(净超300 {net10:+5.2f}%) | [25优:{d25:+5.2f} 26优:{d26:+5.2f}]")


if __name__ == "__main__":
    main()
