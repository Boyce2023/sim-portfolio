#!/opt/homebrew/bin/python3.13
"""W5 Part B2: Quantitative peer-excess & microstructure profile of Buwen's 71 Feishu underlined stocks vs L3 peers."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
OUT = RD / "w5_astock2_track_alpha"

ros = json.loads((RD / "research_feishu_buwen_selected_roster.json").read_text())
raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}

# Collect reviewed segments -> (doc_grp, selected_codes, peer_codes)
seg_sel = {}
for doc_nm, d in ros["docs"].items():
    for s in d.get("reviewed_segments") or []:
        seg = s["seg"]
        sel_codes = sorted({x["code6"] for x in s.get("selected_stocks") or [] if x.get("code6")})
        pool = sorted(set(seg_to_codes.get(seg, [])) | set(s.get("l3_pool_codes") or []))
        if sel_codes and len(pool) >= 3:
            seg_sel[seg] = {"doc": doc_nm, "sel": sel_codes, "peers": sorted(set(pool) - set(sel_codes)), "pool": pool}

all_codes = sorted({c for v in seg_sel.values() for c in v["pool"]})
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
ws_24_26 = ws[(ws["trade_date"] >= "2024-09-01") & (ws["l3_name"].isin(seg_sel.keys()))].copy()

# Load PIT features + open/close for 2024-09-01..2026-12-18
fc = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
    .select(["date", "code6", "name", "open", "close", "qfq_factor", "pre_close", "real_free_mcap_yi", "float_mv_yi", "amt_20d_mean", "turn_20d_mean", "ret_60d", "zt_cnt_60d", "fund_cnt_strict_pit", "fund_hold_pct_float", "top50_pm_curr_yr_cnt"])
    .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-09-01") & pl.col("code6").is_in(all_codes))
    .with_columns([
        pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
        pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
          .then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
    ])
    .with_columns([
        (pl.col("open") / pl.col("qfq")).alias("open"),
        (pl.col("close") / pl.col("qfq")).alias("close"),
    ])
    .collect(engine="streaming")
    .to_pandas()
)
fc["is_20cm"] = fc["code6"].str.startswith(("30", "68"))
fc_by_dt = {dt: g.set_index("code6") for dt, g in fc.groupby("dt")}

dts = sorted(fc["dt"].unique().tolist()); dt2i = {d: i for i, d in enumerate(dts)}
cds = sorted(fc["code6"].unique().tolist()); cd2j = {c: j for j, c in enumerate(cds)}
O = np.full((len(dts), len(cds)), np.nan, np.float32)
C = np.full((len(dts), len(cds)), np.nan, np.float32)
ri = np.array([dt2i[x] for x in fc["dt"].tolist()], np.int32)
ci = np.array([cd2j[x] for x in fc["code6"].tolist()], np.int32)
O[ri, ci] = fc["open"].to_numpy(); C[ri, ci] = fc["close"].to_numpy()

def avg_fwd(codes, buy_dt, horizon=20):
    if buy_dt not in dt2i: return np.nan, np.nan
    i0 = dt2i[buy_dt]
    js = [cd2j[c] for c in codes if c in cd2j]
    if not js: return np.nan, np.nan
    o0 = O[i0, js]; m0 = np.isfinite(o0) & (o0 > 0)
    if not m0.any(): return np.nan, np.nan
    jv = [js[q] for q in range(len(js)) if m0[q]]; o0v = o0[m0]
    end = min(len(dts), i0 + horizon)
    ck = C[i0:end, jv]
    rmat = np.where((ck > 0) & np.isfinite(ck), (ck / o0v[None, :] - 1.0) * 100.0, np.nan)
    # Stock-level max over horizon, then equal-weight across stocks (also track-level curve max)
    curve = np.nanmean(rmat, axis=1)
    mx = float(np.nanmax(curve)) if np.isfinite(curve).any() else np.nan
    end_r = float(curve[-1]) if np.isfinite(curve[-1]) else np.nan
    return mx, end_r

# Compare Buwen selected vs unselected peers on every wave start (2024-09..2026-12)
wave_comp = []
for _, r in ws_24_26.iterrows():
    seg, dt, bdt = r["l3_name"], r["trade_date"], r["buy_date"]
    info = seg_sel[seg]
    s_mx15, s_d15 = avg_fwd(info["sel"], bdt, 15)
    p_mx15, p_d15 = avg_fwd(info["peers"], bdt, 15)
    s_mx40, s_d40 = avg_fwd(info["sel"], bdt, 40)
    p_mx40, p_d40 = avg_fwd(info["peers"], bdt, 40)
    if np.isfinite(s_mx15) and np.isfinite(p_mx15):
        wave_comp.append({
            "doc": info["doc"], "seg": seg, "dt": dt, "buy_dt": bdt,
            "sel_mx15": s_mx15, "peer_mx15": p_mx15, "ex_mx15": s_mx15 - p_mx15,
            "sel_d15": s_d15, "peer_d15": p_d15, "ex_d15": s_d15 - p_d15,
            "sel_mx40": s_mx40, "peer_mx40": p_mx40, "ex_mx40": s_mx40 - p_mx40,
        })

wdf = pd.DataFrame(wave_comp)
wdf.to_csv(OUT / "w5_buwen_71_vs_peers_waves.csv", index=False)
print(f"=== BUWEN 71 SELECTED vs UNSELECTED L3 PEERS (2024-09..2026-12, n={len(wdf)} wave events across {wdf.seg.nunique()} segs) ===")
for grp_lbl, sub in [("ALL 21 SEGS", wdf), ("机器人与高端制造", wdf[wdf.doc == "机器人与高端制造"]), ("大消费与出行出海", wdf[wdf.doc == "大消费与出行出海"])]:
    print(f"  {grp_lbl:12} (n={len(sub):3d}): 15d高 选股={sub.sel_mx15.mean():5.2f}% vs 同行={sub.peer_mx15.mean():5.2f}% (超额{sub.ex_mx15.mean():+5.2f}%, 胜率{(sub.ex_mx15>0).mean()*100:4.1f}%) | 40d高 选股={sub.sel_mx40.mean():5.2f}% vs 同行={sub.peer_mx40.mean():5.2f}% (超额{sub.ex_mx40.mean():+5.2f}%)")

# Profile comparison at latest date (2026-12-18) AND average over 2025-2026 wave starts
prof_sel, prof_peer = [], []
for seg, info in seg_sel.items():
    for dt in ["2025-06-30", "2026-06-30", "2026-12-18"]:
        if dt not in fc_by_dt: continue
        g = fc_by_dt[dt]
        for c in info["sel"]:
            if c in g.index: prof_sel.append({"doc": info["doc"], "seg": seg, **g.loc[c].to_dict()})
        for c in info["peers"]:
            if c in g.index: prof_peer.append({"doc": info["doc"], "seg": seg, **g.loc[c].to_dict()})

ps, pp = pd.DataFrame(prof_sel), pd.DataFrame(prof_peer)
print("\n=== QUANTITATIVE MICROSTRUCTURE PROFILE: BUWEN SELECTED (71) vs UNSELECTED PEERS ===")
for doc_lbl in ["ALL", "机器人与高端制造", "大消费与出行出海"]:
    a = ps if doc_lbl == "ALL" else ps[ps.doc == doc_lbl]
    b = pp if doc_lbl == "ALL" else pp[pp.doc == doc_lbl]
    print(f"  [{doc_lbl}] 自由流通市值中位: 选{a.real_free_mcap_yi.median():.1f}亿 vs 落选{b.real_free_mcap_yi.median():.1f}亿 | 20d日均成交中位: 选{a.amt_20d_mean.median():.2f}亿 vs 落选{b.amt_20d_mean.median():.2f}亿 | 60日涨停次数均: 选{a.zt_cnt_60d.mean():.2f} vs 落选{b.zt_cnt_60d.mean():.2f} | 20cm占比: 选{a.is_20cm.mean()*100:.1f}% vs 落选{b.is_20cm.mean()*100:.1f}% | 公募家数中位: 选{a.fund_cnt_strict_pit.median():.0f} vs 落选{b.fund_cnt_strict_pit.median():.0f} | Top50基金经理均: 选{a.top50_pm_curr_yr_cnt.mean():.2f} vs 落选{b.top50_pm_curr_yr_cnt.mean():.2f}")

# Per-segment excess table
print("\n=== PER-SEGMENT EXCESS (15d max & 40d max) ===")
for seg, g in wdf.groupby("seg"):
    print(f"  {seg:16} (n={len(g):2d}): 15d超额={g.ex_mx15.mean():+6.2f}% (胜{(g.ex_mx15>0).mean()*100:4.0f}%) | 40d超额={g.ex_mx40.mean():+6.2f}%")
print(f"DONE B2 in {time.time()-t0:.2f}s")
