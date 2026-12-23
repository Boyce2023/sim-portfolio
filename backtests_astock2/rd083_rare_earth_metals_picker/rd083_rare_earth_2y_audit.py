#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD083: Full 2-Year (2025-2026) Strict-PIT, Zero-PE, Zero-yfinance Backtest for 稀土永磁与战略小金属 (6 L3 segs, 43 stocks, focus on 11 NdFeB stocks)."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
POOLS_JSON = DATA / "mainline_master/l3_core_pools_latest.json"
DAILY_PQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PQ = DATA / "feature_store/zsxq_stock_pit_features.parquet"
BROKER_PQ = DATA / "a_broker_reports_5y_pit.parquet"
CSI_PQ = ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
CSI_JSON = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w5_astock2_track_alpha/csi300_2y_cache.json"
OUT_DIR = Path(__file__).resolve().parent
COST_PCT = 1.20  # 120 bps round-trip friction


def load_csi300() -> dict[str, tuple[float, float]]:
    m: dict[str, tuple[float, float]] = {}
    if CSI_PQ.exists():
        df = pd.read_parquet(CSI_PQ)
        for _, r in df.iterrows():
            m[str(r["date"])[:10]] = (float(r["csi300_open"]), float(r["csi300_close"]))
    if CSI_JSON.exists():
        j = json.loads(CSI_JSON.read_text(encoding="utf-8"))
        rows = j.get("data") or j.get("rows") or j if isinstance(j, dict) else j
        if isinstance(rows, dict):
            for d, v in rows.items():
                if isinstance(v, dict):
                    m[str(d)[:10]] = (float(v.get("open", v.get("close", 0))), float(v.get("close", 0)))
                elif isinstance(v, (int, float)):
                    m[str(d)[:10]] = (float(v), float(v))
        elif isinstance(rows, list):
            for r in rows:
                d = str(r.get("date", ""))[:10]
                if d:
                    m[d] = (float(r.get("open", r.get("close", 0))), float(r.get("close", 0)))
    return m


def load_data():
    pools = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    segs = pools["l1_segments"]["稀土永磁与战略小金属"]
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in segs}
    all_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

    # Load daily prices (active + delisted) from 2024-06-01 for 120d lookbacks prior to 2025-01-02
    cols = ["ticker", "date", "open", "high", "low", "close", "amount", "qfq_factor"]
    dfs = []
    for p in (DAILY_PQ, DELIST_PQ):
        if p.exists():
            d = (
                pl.scan_parquet(p)
                .select(cols)
                .filter((pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01"))
                .with_columns([
                    pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
                    pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                    pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qf"),
                ])
                .with_columns([
                    (pl.col("open") / pl.col("qf")).alias("ao"),
                    (pl.col("high") / pl.col("qf")).alias("ah"),
                    (pl.col("low") / pl.col("qf")).alias("al"),
                    (pl.col("close") / pl.col("qf")).alias("ac"),
                ])
                .select(["code", "dt", "open", "ao", "ah", "al", "ac", "amount"])
                .collect(engine="streaming").to_pandas()
            )
            dfs.append(d)
    px = pd.concat(dfs, ignore_index=True).drop_duplicates(["code", "dt"], keep="first").sort_values(["code", "dt"])

    # All-A equal-weight daily return & CSI300 benchmark from a_daily
    mkt = (
        pl.scan_parquet(DAILY_PQ)
        .select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01")
        .with_columns([
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            (pl.col("close") / pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0)).alias("ac"),
        ])
        .sort(["code", "dt"])
        .with_columns((pl.col("ac") / pl.col("ac").shift(1).over("code") - 1.0).alias("ret"))
        .filter((pl.col("ret") > -0.25) & (pl.col("ret") < 0.25))
        .group_by("dt").agg(pl.col("ret").mean().alias("mkt_ret"))
        .sort("dt").collect(engine="streaming").to_pandas().set_index("dt")["mkt_ret"]
    )

    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "is_st", "amt_yi", "amt_20d_mean", "real_free_mcap_yi", "fund_hold_pct_float"])
        .filter((pl.col("code6").is_in(all_codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01"))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .sort(["code6", "dt"]).collect(engine="streaming").to_pandas()
    )
    zf = (
        pl.scan_parquet(ZSXQ_PQ)
        .select(["trade_date", "code6", "eod_indep_cnt"])
        .filter((pl.col("code6").is_in(all_codes)) & (pl.col("trade_date") >= "2024-09-01"))
        .collect(engine="streaming").to_pandas()
    )
    br = (
        pl.scan_parquet(BROKER_PQ)
        .select(["publish_date", "code"])
        .filter((pl.col("code").is_in(all_codes)) & (pl.col("publish_date") >= "2024-06-01"))
        .collect(engine="streaming").to_pandas()
    )
    return seg_to_codes, all_codes, px, mkt, sfc, zf, br


def build_wave_samples(seg_to_codes, px, mkt, sfc, zf, br, csi):
    pv_o = px.pivot_table(index="dt", columns="code", values="ao")
    pv_c = px.pivot_table(index="dt", columns="code", values="ac")
    pv_h = px.pivot_table(index="dt", columns="code", values="ah")
    pv_l = px.pivot_table(index="dt", columns="code", values="al")
    pv_a = px.pivot_table(index="dt", columns="code", values="amount")
    pv_raw_o = px.pivot_table(index="dt", columns="code", values="open")
    ret1 = pv_c.pct_change()
    vr5_m = pv_a.rolling(5, min_periods=3).mean() / pv_a.rolling(20, min_periods=10).mean()
    r20_m = pv_c / pv_c.shift(20) - 1.0
    r60_m = pv_c / pv_c.shift(60) - 1.0
    r120_m = pv_c / pv_c.shift(120) - 1.0
    ma5_m = pv_c.rolling(5, min_periods=5).mean()
    ma10_m = pv_c.rolling(10, min_periods=10).mean()

    sfc_idx = sfc.set_index(["dt", "code6"])
    name_map = sfc.groupby("code6")["name"].last().to_dict()
    dts = list(pv_c.index)
    dt_to_i = {d: i for i, d in enumerate(dts)}

    # Pre-index zsxq & broker dates per code for fast PIT lookbacks
    zf_pos = zf[zf["eod_indep_cnt"].fillna(0) > 0]
    z_dates = {c: sorted(g["trade_date"].unique().tolist()) for c, g in zf_pos.groupby("code6")}
    b_dates = {c: sorted(g["publish_date"].tolist()) for c, g in br.groupby("code")}

    def count_in_win(arr, lo, hi):
        if not arr:
            return 0
        import bisect
        return bisect.bisect_right(arr, hi) - bisect.bisect_left(arr, lo)

    def exit_ret(code, bi, rule):
        o1 = pv_o.iat[bi, pv_o.columns.get_loc(code)]
        if not np.isfinite(o1) or o1 <= 0:
            return np.nan
        ci = pv_c.columns.get_loc(code)
        max_k = min(20, len(dts) - bi)
        streak = 0
        for k in range(max_k):
            idx = bi + k
            c_v = pv_c.iat[idx, ci]
            if not np.isfinite(c_v):
                continue
            if rule == "MA5_1d":
                m = ma5_m.iat[idx, ci]
                if k >= 1 and np.isfinite(m) and c_v < m:
                    return (c_v / o1 - 1.0) * 100.0
            elif rule == "MA5_2d":
                m = ma5_m.iat[idx, ci]
                streak = streak + 1 if (np.isfinite(m) and c_v < m) else 0
                if k >= 2 and streak >= 2:
                    return (c_v / o1 - 1.0) * 100.0
            elif rule == "MA10_1d":
                m = ma10_m.iat[idx, ci]
                if k >= 1 and np.isfinite(m) and c_v < m:
                    return (c_v / o1 - 1.0) * 100.0
            elif rule == "MA10_2d":
                m = ma10_m.iat[idx, ci]
                streak = streak + 1 if (np.isfinite(m) and c_v < m) else 0
                if k >= 2 and streak >= 2:
                    return (c_v / o1 - 1.0) * 100.0
        end_c = pv_c.iat[min(bi + 19, len(dts) - 1), ci]
        return (end_c / o1 - 1.0) * 100.0 if np.isfinite(end_c) else np.nan

    rows = []
    for seg, cs in seg_to_codes.items():
        cs_ok = [c for c in cs if c in pv_c.columns]
        seg_r = ret1[cs_ok].mean(axis=1)
        seg_vr = vr5_m[cs_ok].mean(axis=1)
        last_wave_i = -99
        for i, td in enumerate(dts):
            if td < "2025-01-02" or td > "2026-12-10":
                continue
            if i + 1 >= len(dts):
                continue
            mk = mkt.get(td, np.nan)
            if not np.isfinite(mk) or not np.isfinite(seg_r.iat[i]) or not np.isfinite(seg_vr.iat[i]):
                continue
            ex_r = (seg_r.iat[i] - mk) * 100.0
            if ex_r >= 1.8 and seg_vr.iat[i] >= 1.15 and (i - last_wave_i) >= 8:
                last_wave_i = i
                bi = i + 1
                bd = dts[bi]
                lo60 = dts[max(0, i - 59)]
                lo120 = (pd.Timestamp(td) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
                wave_rows = []
                for c in cs_ok:
                    raw_o = pv_raw_o.at[bd, c] if bd in pv_raw_o.index else np.nan
                    p0, o1 = pv_c.at[td, c], pv_o.at[bd, c]
                    if not (np.isfinite(raw_o) and raw_o > 0 and np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0):
                        continue
                    gap = (o1 / p0 - 1.0) * 100.0
                    is_yizi = (gap >= 9.5) and (pv_h.at[bd, c] == pv_l.at[bd, c])
                    if is_yizi or gap >= 19.5:
                        continue
                    if (td, c) in sfc_idx.index:
                        sr = sfc_idx.loc[(td, c)]
                        if isinstance(sr, pd.DataFrame):
                            sr = sr.iloc[-1]
                        if bool(sr["is_st"]):
                            continue
                        fm = float(sr["real_free_mcap_yi"]) if pd.notna(sr["real_free_mcap_yi"]) else np.nan
                        a20 = float(sr["amt_20d_mean"]) if pd.notna(sr["amt_20d_mean"]) else np.nan
                        fh = float(sr["fund_hold_pct_float"]) if pd.notna(sr["fund_hold_pct_float"]) else 0.0
                    else:
                        fm, a20, fh = np.nan, np.nan, 0.0
                    # Horizon returns from T+1 open
                    def hret(h):
                        ei = min(bi + h - 1, len(dts) - 1)
                        ev = pv_c.at[dts[ei], c]
                        return (ev / o1 - 1.0) * 100.0 if np.isfinite(ev) else np.nan
                    def csi_hret(h):
                        ei = min(bi + h - 1, len(dts) - 1)
                        co = csi.get(bd, (np.nan, np.nan))[0]
                        cc = csi.get(dts[ei], (np.nan, np.nan))[1]
                        return (cc / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(cc)) else np.nan
                    win_c = pv_c.iloc[bi:min(bi + 20, len(dts))][c].dropna()
                    max20 = float((win_c.max() / o1 - 1.0) * 100.0) if len(win_c) else np.nan
                    dd20 = float((win_c.min() / o1 - 1.0) * 100.0) if len(win_c) else np.nan
                    wave_rows.append({
                        "seg": seg, "td": td, "bd": bd, "yr": bd[:4], "ym": bd[:7],
                        "code": c, "name": name_map.get(c, c), "is20": c.startswith(("30", "68")),
                        "gap": gap, "t0_ret": float(ret1.at[td, c] * 100.0) if pd.notna(ret1.at[td, c]) else np.nan,
                        "vr5": float(vr5_m.at[td, c]) if pd.notna(vr5_m.at[td, c]) else np.nan,
                        "r20": float(r20_m.at[td, c] * 100.0) if pd.notna(r20_m.at[td, c]) else np.nan,
                        "r60": float(r60_m.at[td, c] * 100.0) if pd.notna(r60_m.at[td, c]) else np.nan,
                        "r120": float(r120_m.at[td, c] * 100.0) if pd.notna(r120_m.at[td, c]) else np.nan,
                        "fmcap": fm, "amt20": a20, "fhold": fh,
                        "zd60": count_in_win(z_dates.get(c, []), lo60, td),
                        "br120": count_in_win(b_dates.get(c, []), lo120, td),
                        "d1": hret(1), "d5": hret(5), "d10": hret(10), "d20": hret(20),
                        "csi_d1": csi_hret(1), "csi_d5": csi_hret(5), "csi_d10": csi_hret(10), "csi_d20": csi_hret(20),
                        "max20": max20, "dd20": dd20,
                        "ma5_1d": exit_ret(c, bi, "MA5_1d"), "ma5_2d": exit_ret(c, bi, "MA5_2d"),
                        "ma10_1d": exit_ret(c, bi, "MA10_1d"), "ma10_2d": exit_ret(c, bi, "MA10_2d"),
                    })
                if len(wave_rows) >= 4:
                    wdf = pd.DataFrame(wave_rows)
                    for col in ("d1", "d5", "d10", "d20", "max20", "ma5_1d", "ma5_2d", "ma10_1d", "ma10_2d"):
                        wdf[f"{col}_ex"] = wdf[col] - wdf[col].mean()
                    rows.append(wdf)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fetch_live_ndfeb(codes: list[str]) -> list[dict]:
    syms = [("sh" if c.startswith(("6", "9")) else "sz") + c for c in codes]
    req = urllib.request.Request("http://qt.gtimg.cn/q=" + ",".join(syms), headers={"User-Agent": "Mozilla/5.0"})
    txt = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=8).read().decode("gbk", errors="ignore")
    out = []
    for ln in txt.splitlines():
        if '="' not in ln: continue
        p = ln.split('="', 1)[1].rstrip('";').split("~")
        if len(p) > 44:
            pc, op, now = float(p[4]), float(p[5]), float(p[3])
            if pc > 0 and op > 0:
                out.append({
                    "code": p[2], "name": p[1], "gap": (op / pc - 1) * 100,
                    "day_chg": (now / pc - 1) * 100, "o2n": (now / op - 1) * 100,
                    "amt_yi": float(p[37]) / 1e4 if p[37] else 0.0, "fmcap": float(p[44]) if p[44] else 0.0,
                })
    return out


def main():
    seg_to_codes, all_codes, px, mkt, sfc, zf, br = load_data()
    csi = load_csi300()
    df = build_wave_samples(seg_to_codes, px, mkt, sfc, zf, br, csi)
    df.to_parquet(OUT_DIR / "rd083_waves_2y.parquet", index=False)
    print(f"=== [0] 2Y 稀土永磁与战略小金属全池概览 (2025-01-02 至 2026-12-10, 6 细池 {len(all_codes)} 票) ===")
    for seg, g in df.groupby("seg"):
        nw = g["bd"].nunique()
        w_eq = g.groupby("bd")[["d1", "d5", "d10", "d20", "csi_d5", "csi_d10", "csi_d20", "ma5_1d", "ma5_2d", "ma10_1d", "ma10_2d"]].mean()
        n5 = (w_eq["d5"] - COST_PCT - w_eq["csi_d5"]).mean()
        n10 = (w_eq["d10"] - COST_PCT - w_eq["csi_d10"]).mean()
        n20 = (w_eq["d20"] - COST_PCT - w_eq["csi_d20"]).mean()
        print(f"  {seg:16} 波次={nw:2d} | D1={w_eq.d1.mean():+5.2f}% D5={w_eq.d5.mean():+5.2f}%(净超300 {n5:+5.2f}%) D10={w_eq.d10.mean():+5.2f}%(净超300 {n10:+5.2f}%) D20={w_eq.d20.mean():+5.2f}%(净超300 {n20:+5.2f}%) | MA5_1d={w_eq.ma5_1d.mean():+5.2f}% MA5_2d={w_eq.ma5_2d.mean():+5.2f}% MA10_2d={w_eq.ma10_2d.mean():+5.2f}%")

    nd = df[df["seg"] == "钕铁硼稀土永磁材料"].copy()
    print(f"\n=== [1] 钕铁硼稀土永磁材料 11 票近 2 年弹性与超额排行榜 (波次={nd.bd.nunique()}, 25年={nd[nd.yr=='2025'].bd.nunique()}, 26年={nd[nd.yr=='2026'].bd.nunique()}) ===")
    rows = []
    for (c, nm), g in nd.groupby(["code", "name"]):
        g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        hi = g[g.gap >= 2.0]
        rows.append({
            "code": c, "name": nm, "n": len(g), "fm": g.fmcap.median(),
            "d1": g.d1.mean(), "d5": g.d5.mean(), "d10": g.d10.mean(), "d20": g.d20.mean(),
            "d5_ex": g.d5_ex.mean(), "d10_ex": g.d10_ex.mean(), "d20_ex": g.d20_ex.mean(),
            "max20": g.max20.mean(), "dd20": g.dd20.mean(), "win_pool10": (g.d10_ex > 0).mean() * 100,
            "ex25": g25.d10_ex.mean() if len(g25) else np.nan, "ex26": g26.d10_ex.mean() if len(g26) else np.nan,
            "hi_n": len(hi), "hi_d1": hi.d1.mean() if len(hi) else np.nan, "hi_d5": hi.d5.mean() if len(hi) else np.nan,
        })
    rdf = pd.DataFrame(rows).sort_values("d10_ex", ascending=False)
    for _, r in rdf.iterrows():
        hi_s = f"高开>=2%(n={int(r.hi_n)}):D1={r.hi_d1:+5.2f}% D5={r.hi_d5:+5.2f}%" if r.hi_n >= 1 else "高开>=2%:无"
        print(f"  {r['name']:5}({r.code}) 自由流通中位{r.fm:4.0f}亿 n={int(r.n):2d} | D1={r.d1:+5.2f}% D5={r.d5:+5.2f}%(超池{r.d5_ex:+5.2f}%) D10={r.d10:+5.2f}%(超池{r.d10_ex:+5.2f}%) D20={r.d20:+5.2f}%(超池{r.d20_ex:+5.2f}%) | Max20={r.max20:+5.1f}% DD20={r.dd20:+5.1f}% 跑赢池{r.win_pool10:4.0f}% | 25超={r.ex25:+5.2f}% 26超={r.ex26:+5.2f}% | {hi_s}")

    print(f"\n=== [2] 全 L1(6 细池 n={len(df)}) 10 因子单因子方向与 2025 vs 2026 稳定性 ===")
    buckets = [
        ("自由流通<30亿", df.fmcap < 30), ("自由流通30至80亿", (df.fmcap >= 30) & (df.fmcap < 80)), ("自由流通>=80亿", df.fmcap >= 80),
        ("20日均额<1.5亿", df.amt20 < 1.5), ("20日均额1.5至5亿", (df.amt20 >= 1.5) & (df.amt20 < 5)), ("20日均额>=5亿", df.amt20 >= 5),
        ("竞价低开(<0%)", df.gap < 0), ("竞价温和(0至2%)", (df.gap >= 0) & (df.gap < 2)), ("竞价偏高(2至4%)", (df.gap >= 2) & (df.gap < 4)), ("竞价极高(>=4%)", df.gap >= 4),
        ("昨首日大涨(>=6%)", df.t0_ret >= 6), ("昨首日温和(2至6%)", (df.t0_ret >= 2) & (df.t0_ret < 6)), ("昨首日滞涨(<2%)", df.t0_ret < 2),
        ("5日量比>=1.5x", df.vr5 >= 1.5), ("5日量比1.0至1.5x", (df.vr5 >= 1.0) & (df.vr5 < 1.5)), ("5日量比<1.0x", df.vr5 < 1.0),
        ("前20日强势(>=10%)", df.r20 >= 10), ("前20日温和(0至10%)", (df.r20 >= 0) & (df.r20 < 10)), ("前20日下跌(<0%)", df.r20 < 0),
        ("前120日正收益(>=0%)", df.r120 >= 0), ("前120日套牢(<0%)", df.r120 < 0),
        ("星球60d>=10天", df.zd60 >= 10), ("星球60d=1至9天", (df.zd60 >= 1) & (df.zd60 < 10)), ("星球60d=0天", df.zd60 == 0),
        ("研报6m>=5篇", df.br120 >= 5), ("研报6m=1至4篇", (df.br120 >= 1) & (df.br120 < 5)), ("研报6m=0篇", df.br120 == 0),
        ("公募重仓>=8%", df.fhold >= 8), ("公募低配<3%", df.fhold < 3),
        ("20cm(30/68)", df.is20), ("10cm主板", ~df.is20),
    ]
    for lbl, m in buckets:
        g = df[m]
        if len(g) < 15: continue
        g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        print(f"  {lbl:16} n={len(g):4d} | D1超={g.d1_ex.mean():+5.2f}% D5超={g.d5_ex.mean():+5.2f}% D10超={g.d10_ex.mean():+5.2f}% D20超={g.d20_ex.mean():+5.2f}% | [25D10超:{g25.d10_ex.mean():+5.2f} 26D10超:{g26.d10_ex.mean():+5.2f}] | Max20={g.max20.mean():+5.1f}%")

    print("\n=== [3] 仅看 钕铁硼稀土永磁材料 (n=%d) 关键因子分桶 ===" % len(nd))
    for lbl, m in [
        ("自由流通<40亿", nd.fmcap < 40), ("自由流通40至80亿", (nd.fmcap >= 40) & (nd.fmcap < 80)), ("自由流通>=80亿", nd.fmcap >= 80),
        ("竞价<0%", nd.gap < 0), ("竞价0至2%", (nd.gap >= 0) & (nd.gap < 2)), ("竞价>=2%", nd.gap >= 2),
        ("前120日>=0%", nd.r120 >= 0), ("前120日<0%(半年套牢)", nd.r120 < 0),
        ("前20日>=10%", nd.r20 >= 10), ("前20日<10%", nd.r20 < 10),
        ("20cm(30/68)", nd.is20), ("10cm主板", ~nd.is20),
    ]:
        g = nd[m]
        if len(g) < 5: continue
        g25, g26 = g[g.yr == "2025"], g[g.yr == "2026"]
        print(f"  {lbl:18} n={len(g):3d} | D1超={g.d1_ex.mean():+5.2f}% D5超={g.d5_ex.mean():+5.2f}% D10超={g.d10_ex.mean():+5.2f}% D20超={g.d20_ex.mean():+5.2f}% | [25:{g25.d10_ex.mean() if len(g25) else np.nan:+5.2f} 26:{g26.d10_ex.mean() if len(g26) else np.nan:+5.2f}]")

    print("\n=== [4] 今日实盘 钕铁硼 11 票实时行情 ===")
    live = sorted(fetch_live_ndfeb(seg_to_codes["钕铁硼稀土永磁材料"]), key=lambda x: -x["o2n"])
    if live:
        avg_o2n = np.mean([x["o2n"] for x in live])
        print(f"  全池 11 票开盘至今均值: {avg_o2n:+.2f}%")
        for x in live:
            print(f"  {x['name']:5}({x['code']}) 开盘{x['gap']:+6.2f}% | 现涨{x['day_chg']:+6.2f}% | 开盘至今{x['o2n']:+6.2f}% | 额{x['amt_yi']:5.2f}亿 | 流通{x['fmcap']:5.0f}亿")


if __name__ == "__main__":
    main()
