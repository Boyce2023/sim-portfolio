#!/opt/homebrew/bin/python3.13
"""RD080: Two 2-Year All-Industry Backtests (2025/01-2026/12, 100% PIT, QFQ + delisted + 120 bps + 5m VWAP).
BT1: Auction Open Gap Height (rank & absolute buckets) across all industries & Robotics.
BT2: Uptrend Divergence Day (track <= -1% after rising) + Next-day Top-2 still same L1/L3 -> Least-fallen stocks."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes, seg_to_l1, seg_to_grp = {}, {}, {}
for l1, segs in raw["l1_segments"].items():
    for s in segs:
        seg_to_codes[s["seg"]] = [str(c)[:6] for c in s["codes"]]
        seg_to_l1[s["seg"]] = l1
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
for s, g in ws[["l3_name", "group"]].drop_duplicates().itertuples(index=False):
    seg_to_grp[s] = g
ROBOT_SEGS = {s for s, l1 in seg_to_l1.items() if "机器人" in l1}
all_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2024-11-01")
            .with_columns([pl.col("date").cast(pl.String).str.slice(0,10).alias("dt"), pl.col("ticker").cast(pl.String).str.slice(0,6).alias("code"),
                           pl.when(pl.col("qfq_factor").is_not_null()&(pl.col("qfq_factor")>0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq")])
            .filter(pl.col("code").is_in(all_codes)).with_columns([(pl.col("open")/pl.col("qfq")).alias("ao"), (pl.col("close")/pl.col("qfq")).alias("ac")])
            .select(["dt","code","ao","ac"]).collect(engine="streaming"))
ad = pl.concat([load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_daily.parquet"), load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")], how="vertical").unique(subset=["dt","code"], keep="first")
dts = sorted(ad["dt"].unique().to_list()); dt2i = {d:i for i,d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c:j for j,c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T,N), np.nan, np.float32); C = np.full((T,N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32); ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri,ci] = ad["ao"].to_numpy(); C[ri,ci] = ad["ac"].to_numpy()
del ad
C_df = pd.DataFrame(C); PC = C_df.shift(1).to_numpy(np.float32)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(np.float32)
MA10 = C_df.rolling(10, min_periods=10).mean().to_numpy(np.float32)
RET1 = np.where((C>0)&(PC>0), (C/PC-1.0)*100.0, np.nan)
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","name","is_st","amt_20d_mean","real_free_mcap_yi"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2024-11-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
cd2nm = dict(zip(fc["code6"], fc["name"]))
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
IS_ST = np.zeros((T,N), bool); IS_ST[ri_f, ci_f] = fc["is_st"].fillna(False).to_numpy()
FMCAP = np.full((T,N), np.nan, np.float32); FMCAP[ri_f, ci_f] = fc["real_free_mcap_yi"].to_numpy()
AMT20 = np.full((T,N), np.nan, np.float32); AMT20[ri_f, ci_f] = fc["amt_20d_mean"].to_numpy()
del fc

# Synthetic QFQ equal-weight daily return & nav for all 221 L3 tracks
seg_dr, seg_nav = {}, {}
for seg, cs in seg_to_codes.items():
    js = [cd2j[c] for c in cs if c in cd2j]
    if not js: continue
    dr = np.nanmean(RET1[:, js], axis=1) / 100.0
    seg_dr[seg] = dr; seg_nav[seg] = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))

# 5m 09:35 VWAP slippage lookup (available shards + complete_pit)
wh = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
b_list = []
for c in cds:
    fp = wh / f"{c}.parquet"
    if fp.exists():
        b_list.append(pl.scan_parquet(fp).filter(pl.col("hhmm_int")==935).select(["c6","date","open","high","low","close","volume","amount"]).collect())
f_all = pl.scan_parquet(ROOT/"sim-portfolio/data/all_strategies_5m_complete_pit.parquet").filter((pl.col("hhmm_int")==935)&pl.col("c6").is_in(cds)).select(["c6","date","open","high","low","close","volume","amount"]).with_columns([pl.col(x).cast(pl.Float32) for x in ["open","high","low","close"]]+[pl.col(x).cast(pl.Float64) for x in ["volume","amount"]]).collect(engine="streaming")
if len(f_all): b_list.append(f_all)
b935 = pl.concat(b_list, how="vertical").unique(subset=["c6","date"], keep="first").to_pandas() if b_list else pd.DataFrame()
b935_map = {}
for r in b935.itertuples(index=False):
    if r.open > 0:
        vw = (r.amount/r.volume) if (r.volume>0 and r.amount>0) else (r.open+r.high+r.low+r.close)/4.0
        if not (0.75*r.open <= vw <= 1.25*r.open): vw = (r.open+r.high+r.low+r.close)/4.0
        b935_map[(r.c6, r.date)] = (vw / r.open - 1.0) * 100.0  # first-5m VWAP slippage %
FRIC = 1.20
print(f"Loaded {N} stocks x {T} days + {len(b935_map):,} 5m VWAP bars in {time.time()-t0:.2f}s")

def stock_metrics(bi: int, j: int):
    o0 = float(O[bi, j]); end = min(T, bi + 20); nd = end - bi
    if nd < 5 or not np.isfinite(o0) or o0 <= 0: return None
    ck = C[bi:end, j]; r = (ck / o0 - 1.0) * 100.0
    if not np.isfinite(r[0]) or not np.isfinite(r[4]): return None
    ek5 = next((k for k in range(2, min(nd, 15)) if C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]), min(nd-1, 14))
    ek10 = next((k for k in range(2, nd) if C[bi+k,j]<MA10[bi+k,j] and C[bi+k-1,j]<MA10[bi+k-1,j]), nd - 1)
    slip = b935_map.get((cds[j], dts[bi]), np.nan)
    return dict(d1=float(r[0]), d5=float(r[4])-FRIC, d10=float(r[min(9,nd-1)])-FRIC, d20=float(r[nd-1])-FRIC,
                ma5=float(r[ek5])-FRIC, ma10=float(r[ek10])-FRIC, slip=slip)

def get_buyable_pool(seg: str, ti: int, bi: int, liq_gate: bool = True):
    js = [cd2j[c] for c in seg_to_codes.get(seg, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if liq_gate:
        lj = [j for j in js if np.isfinite(FMCAP[ti,j]) and FMCAP[ti,j]>=20 and np.isfinite(AMT20[ti,j]) and AMT20[ti,j]>=1.0]
        if len(lj) >= 3: js = lj
        else:
            lj2 = [j for j in js if np.isfinite(FMCAP[ti,j]) and FMCAP[ti,j]>=15 and np.isfinite(AMT20[ti,j]) and AMT20[ti,j]>=0.8]
            if len(lj2) >= 3: js = lj2
    return js

# ==================== BACKTEST 1: AUCTION OPEN GAP HEIGHT ====================
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1_df = ssot[ssot["c1_buy"] == True].copy()
ws_2y = ws[(ws["is_wave_start"] == True) & (ws["trade_date"] >= "2025-01-01")].copy()

def run_bt1(events: list[tuple[str, str, str, str]], label: str):
    rows = []
    for tdt, bdt, seg, grp in events:
        if tdt not in dt2i or bdt not in dt2i: continue
        ti, bi = dt2i[tdt], dt2i[bdt]
        js = get_buyable_pool(seg, ti, bi, True)
        if len(js) < 4: continue
        mets = {j: stock_metrics(bi, j) for j in js}
        mets = {j: v for j, v in mets.items() if v is not None and np.isfinite(OGAP[bi, j])}
        if len(mets) < 4: continue
        s_d5 = np.mean([v["d5"] for v in mets.values()])
        s_d20 = np.mean([v["d20"] for v in mets.values()])
        s_m5 = np.mean([v["ma5"] for v in mets.values()])
        s_m10 = np.mean([v["ma10"] for v in mets.values()])
        ranked = sorted(mets.keys(), key=lambda j: -OGAP[bi, j])
        n_k = len(ranked)
        for rk_i, j in enumerate(ranked):
            g = float(OGAP[bi, j]); v = mets[j]
            rk_b = "1_竞价第1名(最高)" if rk_i == 0 else ("2_竞价第2至3名" if rk_i <= 2 else ("4_竞价垫底后2名" if rk_i >= n_k - 2 else "3_竞价中游"))
            gap_b = "A_低开(<0%)" if g < 0 else ("B_微红(0至+1%)" if g < 1 else ("C_温和强(+1至+3%)" if g < 3 else ("D_中高开(+3至+5%)" if g < 5 else "E_爆高开(>=+5%)")))
            rows.append(dict(bdt=bdt, yr=bdt[:4], seg=seg, grp=grp, is_rb=int(seg in ROBOT_SEGS),
                             code=cds[j], gap=g, rk_b=rk_b, gap_b=gap_b,
                             d1=v["d1"], d5=v["d5"], d20=v["d20"], ma5=v["ma5"], ma10=v["ma10"], slip=v["slip"],
                             ex5=v["d5"]-s_d5, ex20=v["d20"]-s_d20, exm5=v["ma5"]-s_m5, exm10=v["ma10"]-s_m10))
    df = pd.DataFrame(rows)
    print(f"\n=== [BT1] {label} (股票日样本 n={len(df):,}, 覆盖 {df.bdt.nunique()} 天) ===")
    for col, hdr in [("rk_b", "赛道内竞价排名"), ("gap_b", "竞价绝对高度分桶")]:
        print(f"  -- {hdr} --")
        for k, g in df.groupby(col):
            if len(g) < 15: continue
            gd = g.groupby("bdt")[["ex5","exm5","exm10","ex20"]].mean()
            g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
            sl = g["slip"].dropna()
            sl_s = f"{sl.mean():+.2f}%" if len(sl) >= 10 else "N/A"
            ma10_vw = g["ma10"].mean() - (sl.mean() if len(sl) >= 10 else 0.0)
            print(f"    {k:18} n={len(g):4d} | 均开={g.gap.mean():+5.2f}% 当日收/开={g.d1.mean():+5.2f}% 5m滑点={sl_s:>6} | D5超={g.ex5.mean():+5.2f}% MA5超={g.exm5.mean():+5.2f}% MA10={g.ma10.mean():+5.2f}%(超{g.exm10.mean():+5.2f}%,VWAP:{ma10_vw:+5.2f}%) D20超={g.ex20.mean():+5.2f}% | [25:{g25.exm10.mean():+5.2f} 26:{g26.exm10.mean():+5.2f}]")
    return df

ev_c1 = [(r.trade_date, r.buy_date, r.l3_name_1, r.group_1) for r in c1_df.itertuples(index=False)]
ev_ws = [(r.trade_date, r.buy_date, r.l3_name, r.group) for r in ws_2y.itertuples(index=False)]
df_c1 = run_bt1(ev_c1, "2年全行业 263个C1能买日 · 竞价高度")
df_ws = run_bt1(ev_ws, "2年全行业 全部波段启动日 · 竞价高度")
run_bt1([x for x in ev_ws if x[2] in ROBOT_SEGS], "机器人8环节单独拆 (90波段) · 竞价高度")

print("\n=== [BT1 分大类对比：竞价第1名(最高) vs 温和强(+1至+3%) vs 爆高开(>=+5%) 超同赛道MA10] ===")
for grp, sub in df_ws.groupby("grp"):
    if len(sub) < 100: continue
    r1 = sub[sub.rk_b=="1_竞价第1名(最高)"]
    g_mid = sub[sub.gap_b=="C_温和强(+1至+3%)"]
    g_hi = sub[sub.gap_b=="E_爆高开(>=+5%)"]
    g_lo = sub[sub.gap_b=="A_低开(<0%)"]
    print(f"  {grp:8} (n={len(sub):5d}) | 竞价第1名: MA10超={r1.exm10.mean():+5.2f}% D20超={r1.ex20.mean():+5.2f}% | +1至+3%超={g_mid.exm10.mean():+5.2f}% | >=+5%超={g_hi.exm10.mean():+5.2f}%(n={len(g_hi):3d}) | 低开超={g_lo.exm10.mean():+5.2f}%")

# ==================== BACKTEST 2: UPTREND DIVERGENCE DAY -> NEXT-DAY TOP2 SAME L1/L3 ====================
# Build map: trade_date T -> next-morning Top2 tracks [(l3_1, l1_1), (l3_2, l1_2)]
# Note: in c1_2y_signals_ssot, row with trade_date=T is computed at T close / T+1 morning for buy_date=T+1!
ssot_s = ssot.sort_values("trade_date").reset_index(drop=True)
div_events_l1, div_events_l3, div_events_excel = [], [], []

# Definition A & B: Scan ALL 476 trading days in ssot!
# On day T (trade_date), look at Top 2 tracks predicted for T+1 morning (l3_name_1, l3_name_2):
# Check if that track (or same-L1 track from T-1..T-3) was rising prior to T (prior 3-5d return > +1.0%) AND dropped <= -1.0% on day T!
for idx_r, sr in ssot_s.iterrows():
    tdt, bdt = sr["trade_date"], sr["buy_date"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    if ti < 6: continue
    top2 = [x for x in (sr["l3_name_1"], sr["l3_name_2"]) if isinstance(x, str) and x in seg_dr]
    prev_top2 = []
    for back in (1, 2, 3):
        if idx_r - back >= 0:
            pr = ssot_s.iloc[idx_r - back]
            for x in (pr["l3_name_1"], pr["l3_name_2"]):
                if isinstance(x, str) and x in seg_dr: prev_top2.append(x)
    prev_l1s = {seg_to_l1.get(x, "") for x in prev_top2}
    prev_l3s = set(prev_top2)
    for rk_t, seg in enumerate(top2, 1):
        dr_t = seg_dr[seg][ti] * 100.0
        # Prior uptrend before day T: 5-day return ending at T-1 > +1.0% (or 3-day > +1.0%)
        pre5 = (seg_nav[seg][ti-1] / seg_nav[seg][ti-6] - 1.0) * 100.0
        pre3 = (seg_nav[seg][ti-1] / seg_nav[seg][ti-4] - 1.0) * 100.0
        if dr_t <= -1.0 and (pre5 >= 1.0 or pre3 >= 1.0):
            l1 = seg_to_l1.get(seg, "")
            # Strict same L1 continuation (was in recent Top-2 same L1 & next morning Top-2 still has same L1)
            if l1 in prev_l1s:
                div_events_l1.append((tdt, bdt, seg, seg_to_grp.get(seg, ""), dr_t, pre5, rk_t))
            if seg in prev_l3s:
                div_events_l3.append((tdt, bdt, seg, seg_to_grp.get(seg, ""), dr_t, pre5, rk_t))

# Also exact Desktop Excel 263 C1 waves: any mid-wave day T (D2..D15 before MA10-2d exit) with prior cum>0 and day T <= -1.0%
for r in c1_df.itertuples(index=False):
    b0, seg = r.buy_date, r.l3_name_1
    if b0 not in dt2i or seg not in seg_dr: continue
    i0 = dt2i[b0]
    cum = 1.0
    for k in range(0, min(14, T - i0 - 2)):
        ti = i0 + k; bi = ti + 1
        dr_k = seg_dr[seg][ti] * 100.0
        if k >= 1 and cum > 1.01 and dr_k <= -1.0:
            # Check if next morning Top2 still has same L1
            row_t = ssot_s[ssot_s["trade_date"] == dts[ti]]
            if not row_t.empty:
                t2 = [row_t.iloc[0]["l3_name_1"], row_t.iloc[0]["l3_name_2"]]
                t2_l1 = {seg_to_l1.get(x, "") for x in t2 if isinstance(x, str)}
                if seg_to_l1.get(seg, "") in t2_l1:
                    div_events_excel.append((dts[ti], dts[bi], seg, seg_to_grp.get(seg, ""), dr_k, (cum-1)*100, 1))
        cum *= (1.0 + (seg_dr[seg][ti] if np.isfinite(seg_dr[seg][ti]) else 0.0))

def eval_div(events, label: str, show_2x2: bool = False):
    seen = set(); rows = []
    for tdt, bdt, seg, grp, dr_t, pre5, rk_t in events:
        if (tdt, seg) in seen: continue
        seen.add((tdt, seg))
        ti, bi = dt2i[tdt], dt2i[bdt]
        js = get_buyable_pool(seg, ti, bi, True)
        if len(js) < 4: continue
        mets = {j: stock_metrics(bi, j) for j in js}
        mets = {j: v for j, v in mets.items() if v is not None and np.isfinite(RET1[ti, j]) and np.isfinite(OGAP[bi, j])}
        if len(mets) < 4: continue
        s_d5 = np.mean([v["d5"] for v in mets.values()]); s_d20 = np.mean([v["d20"] for v in mets.values()])
        s_m5 = np.mean([v["ma5"] for v in mets.values()]); s_m10 = np.mean([v["ma10"] for v in mets.values()])
        # Rank by Day T close return DESC (0 = least fallen / greenest on divergence day!)
        ranked = sorted(mets.keys(), key=lambda j: -RET1[ti, j])
        n_k = len(ranked)
        q25_cut = max(1, int(np.ceil(n_k * 0.25))); q75_cut = n_k - q25_cut
        for ri_k, j in enumerate(ranked):
            rt = float(RET1[ti, j]); gp = float(OGAP[bi, j]); v = mets[j]
            rk_b = "1_分歧日最抗跌第1名" if ri_k == 0 else ("2_最抗跌第2至3名" if ri_k <= 2 else ("4_分歧日跌最惨后2名" if ri_k >= n_k - 2 else "3_中游跌幅"))
            rt_b = "A_逆势大涨(>=+3%)" if rt >= 3 else ("B_逆势小红(0至+3%)" if rt >= 0 else ("C_小跌抗跌(-2至0%)" if rt >= -2 else ("D_中跌(-4至-2%)" if rt >= -4 else "E_深砸(<-4%)")))
            quad = ("抗跌前25%" if ri_k < q25_cut else ("深跌后25%" if ri_k >= q75_cut else "中游50%")) + " x " + ("次日高开(>=+0.5%)" if gp >= 0.5 else ("次日平开(-0.5至+0.5%)" if gp >= -0.5 else "次日低开(<-0.5%)"))
            rows.append(dict(tdt=tdt, bdt=bdt, yr=bdt[:4], seg=seg, grp=grp, is_rb=int(seg in ROBOT_SEGS),
                             code=cds[j], nm=cd2nm.get(cds[j],""), rt=rt, gap=gp, rk_b=rk_b, rt_b=rt_b, quad=quad,
                             d1=v["d1"], d5=v["d5"], d20=v["d20"], ma5=v["ma5"], ma10=v["ma10"], slip=v["slip"],
                             ex5=v["d5"]-s_d5, ex20=v["d20"]-s_d20, exm5=v["ma5"]-s_m5, exm10=v["ma10"]-s_m10))
    df = pd.DataFrame(rows)
    print(f"\n=== [BT2] {label} (共 {len(seen)} 个分歧赛道日, 股票样本 n={len(df):,}) ===")
    if df.empty: return df
    for col, hdr in [("rk_b", "分歧日收盘抗跌排名"), ("rt_b", "分歧日收盘涨跌幅绝对分桶")]:
        print(f"  -- {hdr} --")
        for k, g in df.groupby(col):
            if len(g) < 10: continue
            g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
            print(f"    {k:18} n={len(g):4d} | 分歧日均={g.rt.mean():+5.2f}% 次日开={g.gap.mean():+5.2f}% | D1收/开={g.d1.mean():+5.2f}% D5超={g.ex5.mean():+5.2f}% MA5超={g.exm5.mean():+5.2f}% MA10={g.ma10.mean():+5.2f}%(超{g.exm10.mean():+5.2f}%) D20超={g.ex20.mean():+5.2f}% | [25:{g25.exm10.mean():+5.2f} 26:{g26.exm10.mean():+5.2f}]")
    if show_2x2:
        print("  -- 2x2 交互：分歧日抗跌/深跌 x 次日竞价开盘 --")
        for k, g in df.groupby("quad"):
            if len(g) < 12 or "中游" in k: continue
            g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
            print(f"    {k:28} n={len(g):4d} | D1收/开={g.d1.mean():+5.2f}% D5超={g.ex5.mean():+5.2f}% MA5超={g.exm5.mean():+5.2f}% MA10={g.ma10.mean():+5.2f}%(超{g.exm10.mean():+5.2f}%) D20超={g.ex20.mean():+5.2f}% | [25:{g25.exm10.mean():+5.2f} 26:{g26.exm10.mean():+5.2f}]")
    return df

d_l1 = eval_div(div_events_l1, "全行业分歧日(前涨+当日<=-1%+次日前二同L1大板块)", show_2x2=True)
d_l3 = eval_div(div_events_l3, "严格同L3分歧日(前涨+当日<=-1%+次日前二同L3细池)", show_2x2=False)
d_ex = eval_div(div_events_excel, "桌面Excel 263笔C1持仓途中分歧日(次日前二仍同L1)", show_2x2=False)
eval_div([x for x in div_events_l1 if x[2] in ROBOT_SEGS], "机器人专属分歧日(同L1续推)", show_2x2=False)

# Also inspect last Friday 2026-12-18 丝杠与执行器 divergence -> today 2026-12-21 live!
if "2026-12-18" in dt2i:
    ti18 = dt2i["2026-12-18"]
    print(f"\n=== [实景对照] 上周五 2026-12-18 丝杠与执行器分歧日收盘排名 (当日赛道均跌 {seg_dr['丝杠与执行器'][ti18]*100:+.2f}%) ===")
    js18 = [cd2j[c] for c in seg_to_codes["丝杠与执行器"] if c in cd2j and np.isfinite(RET1[ti18, cd2j[c]])]
    for j in sorted(js18, key=lambda x: -RET1[ti18, x])[:6]:
        print(f"  抗跌前排: {cd2nm.get(cds[j],''):5}({cds[j]}) 12/18收={RET1[ti18,j]:+6.2f}%")
    for j in sorted(js18, key=lambda x: RET1[ti18, x])[:4]:
        print(f"  砸盘后排: {cd2nm.get(cds[j],''):5}({cds[j]}) 12/18收={RET1[ti18,j]:+6.2f}%")
print(f"\nDONE RD080 in {time.time()-t0:.2f}s")
