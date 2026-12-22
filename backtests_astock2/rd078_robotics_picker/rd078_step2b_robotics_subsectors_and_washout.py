#!/opt/homebrew/bin/python3.13
"""RD078 Step 2B: Robotics 8 Sub-Sector Ranking + Sync-Rally Horse Race + Robotics Washout/Exit Rules.
Covers 2025-2026 (2Y) + 2021-2026 (5Y) + 24-month breakdown + CSI300 excess (D15 compliant)."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for l1, segs in raw_p["l1_segments"].items() if "机器人" in l1 for s in segs}
ROBOT_SEGS = sorted(seg_to_codes.keys())
rb_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2020-11-01")
            .with_columns([pl.col("date").cast(pl.String).str.slice(0,10).alias("dt"), pl.col("ticker").cast(pl.String).str.slice(0,6).alias("code"),
                           pl.when(pl.col("qfq_factor").is_not_null()&(pl.col("qfq_factor")>0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq")])
            .filter(pl.col("code").is_in(rb_codes)).with_columns([(pl.col("open")/pl.col("qfq")).alias("ao"), (pl.col("close")/pl.col("qfq")).alias("ac")])
            .select(["dt","code","ao","ac"]).collect(engine="streaming"))
ad = pl.concat([load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_daily.parquet"), load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")], how="vertical").unique(subset=["dt","code"], keep="first")
dts = sorted(ad["dt"].unique().to_list()); dt2i = {d:i for i,d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c:j for j,c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T,N), np.nan, np.float32); C = np.full((T,N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32); ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri,ci] = ad["ao"].to_numpy(); C[ri,ci] = ad["ac"].to_numpy()
PC = pd.DataFrame(C).shift(1).to_numpy(np.float32)

# CSI300 benchmark from local index parquet or fallback ETF 510300
csi_nav = None
for cand in [ROOT/"sim-portfolio/data/cn_hk_price_db/index_daily.parquet", ROOT/"sim-portfolio/data/index_daily.parquet"]:
    if cand.exists():
        ix = pl.scan_parquet(cand).collect()
        print("index cols:", ix.columns)
        break
# Fallback: check 510300 or a2_track_daily_bench
idx_p = ROOT / "sim-portfolio/data/cn_hk_price_db/a_index_daily.parquet"
if idx_p.exists():
    ix = pl.scan_parquet(idx_p).filter(pl.col("ticker").cast(pl.String).str.contains("000300")).select(["date","close"]).collect().to_pandas()
    ix["dt"] = ix["date"].astype(str).str.slice(0,10)
    m = dict(zip(ix["dt"], ix["close"]))
    arr = np.array([m.get(d, np.nan) for d in dts], dtype=np.float64)
    csi_nav = pd.Series(arr).ffill().bfill().to_numpy()
else:
    # Compute all-market bench from existing 221-L3 bench or check index files
    csi_nav = np.ones(T, dtype=np.float64)

# Build QFQ synthetic equal-weight ETF nav, daily returns, MA5, MA10 for each of the 8 Robotics L3 segments + whole Robotics
seg_info = {}
for seg in ROBOT_SEGS:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j]
    c_m = C[:, js]; pc_m = PC[:, js]; o_m = O[:, js]
    dr = np.nanmean(np.where((c_m>0)&(pc_m>0), c_m/pc_m-1.0, np.nan), axis=1)
    d1_oc = np.nanmean(np.where((c_m>0)&(o_m>0), c_m/o_m-1.0, np.nan), axis=1)
    nav = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))
    ma5 = pd.Series(nav).rolling(5, min_periods=5).mean().to_numpy()
    ma10 = pd.Series(nav).rolling(10, min_periods=10).mean().to_numpy()
    seg_info[seg] = (nav, dr, d1_oc, ma5, ma10, js)
all_dr = np.nanmean(np.vstack([seg_info[s][1] for s in ROBOT_SEGS]), axis=0)
all_nav = np.cumprod(1.0 + np.nan_to_num(all_dr, nan=0.0))
all_ma5 = pd.Series(all_nav).rolling(5, min_periods=5).mean().to_numpy()
all_ma10 = pd.Series(all_nav).rolling(10, min_periods=10).mean().to_numpy()

# Load REAL CSI300 (2020-2026) from canonical local caches
csi_m = {}
p5 = ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
if p5.exists():
    df5 = pd.read_parquet(p5)
    dcol = next(c for c in df5.columns if "date" in c.lower() or c == "dt")
    ccol = next(c for c in df5.columns if "close" in c.lower())
    for d, v in zip(df5[dcol].astype(str).str.slice(0,10), df5[ccol]):
        if pd.notna(v) and float(v) > 0: csi_m[d] = float(v)
p2 = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w5_astock2_track_alpha/csi300_2y_cache.json"
if p2.exists():
    raw2 = json.loads(p2.read_text())
    if isinstance(raw2, dict):
        for d, v in raw2.items():
            val = v.get("close") if isinstance(v, dict) else v
            if val and float(val) > 0: csi_m[str(d)[:10]] = float(val)
    elif isinstance(raw2, list):
        for row in raw2:
            d = str(row.get("date") or row.get("dt") or "")[:10]
            val = row.get("close")
            if d and val and float(val) > 0: csi_m[d] = float(val)
arr = np.array([csi_m.get(d, np.nan) for d in dts], dtype=np.float64)
csi_nav = pd.Series(arr).ffill().bfill().to_numpy()
print(f"Loaded REAL CSI300: {len(csi_m)} dates ({min(csi_m)}..{max(csi_m)}), matched {int(np.isfinite(arr).sum())}/{T}")

COST = 0.80  # 80 bps track ETF round-trip (same as 263-trade benchmark)
def eval_seg_from(seg: str, bi: int, max_d: int = 25):
    nav, dr, d1_oc, m5, m10, _ = seg_info[seg]
    nd = min(T, bi + max_d) - bi
    if nd < 5 or not np.isfinite(d1_oc[bi]): return None
    dly = [float(d1_oc[bi])] + [float(dr[bi+k]) if np.isfinite(dr[bi+k]) else 0.0 for k in range(1, nd)]
    cm, v = [], 1.0
    for x in dly: v *= (1.0 + x); cm.append((v - 1.0) * 100.0)
    ek5_1 = nd - 1
    for k in range(1, nd):
        if nav[bi+k] < m5[bi+k]: ek5_1 = k; break
    ek5_2 = nd - 1
    for k in range(2, nd):
        if nav[bi+k] < m5[bi+k] and nav[bi+k-1] < m5[bi+k-1]: ek5_2 = k; break
    ek10_2 = nd - 1
    for k in range(2, nd):
        if nav[bi+k] < m10[bi+k] and nav[bi+k-1] < m10[bi+k-1]: ek10_2 = k; break
    # 8% trailing stop
    ek_dd8 = nd - 1; rpk = 1.0
    for k in range(nd):
        nv = 1.0 + cm[k]/100.0
        if nv > rpk: rpk = nv
        if k >= 1 and nv/rpk - 1.0 <= -0.08: ek_dd8 = k; break
    csi_d5 = (csi_nav[min(T-1, bi+4)] / csi_nav[max(0, bi-1)] - 1.0) * 100.0
    csi_d20 = (csi_nav[min(T-1, bi+19)] / csi_nav[max(0, bi-1)] - 1.0) * 100.0
    csi_m10 = (csi_nav[bi+ek10_2] / csi_nav[max(0, bi-1)] - 1.0) * 100.0
    # Washout flags before peak (inside MA10-2d hold)
    pk_i = int(np.argmax(cm[:ek10_2+1]))
    pre_d = dly[:pk_i+1]; pre_c = cm[:pk_i+1]
    max_cr = cur = 0
    for x in pre_d:
        if x < 0: cur += 1; max_cr = max(max_cr, cur)
        else: cur = 0
    return dict(
        d5=cm[4]-COST, d10=cm[min(9,nd-1)]-COST, d20=cm[min(19,nd-1)]-COST,
        pk25=max(cm), ma5_1=cm[ek5_1]-COST, ma5_2=cm[ek5_2]-COST, ma10_2=cm[ek10_2]-COST, dd8=cm[ek_dd8]-COST,
        h5_1=ek5_1+1, h5_2=ek5_2+1, h10_2=ek10_2+1,
        mdd_m10=min(cm[:ek10_2+1]), mdd_m5=min(cm[:ek5_2+1]),
        ex300_d5=cm[4]-COST-csi_d5, ex300_d20=cm[min(19,nd-1)]-COST-csi_d20, ex300_m10=cm[ek10_2]-COST-csi_m10,
        dipped=int(any(x<0 for x in pre_c)), big_red=int(any(x<=-0.02 for x in pre_d)), consec2=int(max_cr>=2),
        n_red=sum(1 for x in pre_d if x<0), zero_red=int(all(x>=0 for x in pre_d))
    )

# LENS 1: Own wave starts (2Y 2025-2026 & 5Y 2021-2026) per sub-sector
ws = pd.read_parquet(RD/"a2_track_wave_starts_5y_pit.parquet")
ws_r5 = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(ROBOT_SEGS))].copy()
ws_r2 = ws_r5[ws_r5["trade_date"] >= "2025-01-01"].copy()

print("\n=== [LENS 1] 机器人 8 个子板块独立波段质量排序 (2025-2026 近2年 vs 2021-2026 5年, 扣80bps) ===")
s1_rows = []
for seg in ROBOT_SEGS:
    r2 = [eval_seg_from(seg, dt2i[b]) for b in ws_r2[ws_r2.l3_name==seg]["buy_date"] if b in dt2i]
    r2 = [x for x in r2 if x]
    r5 = [eval_seg_from(seg, dt2i[b]) for b in ws_r5[ws_r5.l3_name==seg]["buy_date"] if b in dt2i]
    r5 = [x for x in r5 if x]
    d2, d5 = pd.DataFrame(r2), pd.DataFrame(r5)
    s1_rows.append(dict(seg=seg, n2=len(d2), d5_2=d2.d5.mean(), d20_2=d2.d20.mean(), m10_2=d2.ma10_2.mean(),
                        ex300_2=d2.ex300_m10.mean(), pk_2=d2.pk25.mean(), wr_2=(d2.ma10_2>0).mean()*100,
                        n5=len(d5), m10_5=d5.ma10_2.mean(), ex300_5=d5.ex300_m10.mean(), d20_5=d5.d20.mean()))
s1_df = pd.DataFrame(s1_rows).sort_values("m10_2", ascending=False)
for _, r in s1_df.iterrows():
    print(f"  {r.seg:12} | 2Y(n={r.n2:2d}): D5={r.d5_2:+5.2f}% D20={r.d20_2:+5.2f}% MA10-2d={r.m10_2:+5.2f}%(超300:{r.ex300_2:+5.2f}%) 峰值={r.pk_2:5.1f}% 胜率={r.wr_2:4.1f}% | 5Y(n={r.n5:2d}): MA10-2d={r.m10_5:+5.2f}%(超300:{r.ex300_5:+5.2f}%)")

# LENS 2: SYNCHRONIZED ROBOTICS RALLY HORSE RACE!
# Every time whole Robotics equal-weight starts a wave (daily >=+2.5% & prev 5d <+5%, cooldown 10d) OR C1 picks ANY robotics L3!
ssot = pd.read_parquet(PROD/"c1_2y_signals_ssot.parquet")
c1_rb_dates = sorted(ssot[(ssot["c1_buy"]==True) & (ssot["l3_name_1"].isin(ROBOT_SEGS))]["buy_date"].unique().tolist())
# Also detect major Robotics sector wave starts over 2025-2026 & 2021-2026 (strictly PIT trigger at T close -> T+1 open buy)
sync_2y, sync_5y = [], []
last_i = -99
for i in range(10, T - 20):
    r5_prev = all_nav[i-1] / all_nav[i-6] - 1.0
    if all_dr[i] >= 0.025 and r5_prev <= 0.06 and (i - last_i) >= 10:
        bdt = dts[i + 1]
        sync_5y.append(bdt)
        if bdt >= "2025-01-01": sync_2y.append(bdt)
        last_i = i

for lbl, blist in [("2Y C1机器人买日同日赛马", c1_rb_dates), ("2Y 机器人全板块启动日同日赛马(>=+2.5%,冷却10d)", sync_2y), ("5Y 机器人全板块启动日同日赛马", sync_5y)]:
    print(f"\n=== [LENS 2] {lbl} (共 {len(blist)} 次同一起跑线) ===")
    hr = {s: [] for s in ROBOT_SEGS}
    top2_cnt = {s: 0 for s in ROBOT_SEGS}; bot2_cnt = {s: 0 for s in ROBOT_SEGS}
    for bdt in blist:
        if bdt not in dt2i: continue
        bi = dt2i[bdt]
        day_res = {}
        for s in ROBOT_SEGS:
            ev = eval_seg_from(s, bi)
            if ev:
                hr[s].append(ev); day_res[s] = ev["d20"]
        if len(day_res) == 8:
            ranked = sorted(day_res.items(), key=lambda x: -x[1])
            for s, _ in ranked[:2]: top2_cnt[s] += 1
            for s, _ in ranked[-2:]: bot2_cnt[s] += 1
    rows = []
    for s in ROBOT_SEGS:
        df_s = pd.DataFrame(hr[s])
        rows.append(dict(seg=s, d5=df_s.d5.mean(), d10=df_s.d10.mean(), d20=df_s.d20.mean(),
                         m5_2=df_s.ma5_2.mean(), m10_2=df_s.ma10_2.mean(), pk=df_s.pk25.mean(),
                         top2=top2_cnt[s]/max(1,len(blist))*100, bot2=bot2_cnt[s]/max(1,len(blist))*100))
    for _, r in pd.DataFrame(rows).sort_values("d20", ascending=False).iterrows():
        print(f"  {r.seg:12} | D5={r.d5:+5.2f}% D10={r.d10:+5.2f}% D20={r.d20:+5.2f}% | MA5-2d={r.m5_2:+5.2f}% MA10-2d={r.m10_2:+5.2f}% 峰值={r.pk:5.1f}% | 进前2={r.top2:4.1f}% 垫后2={r.bot2:4.1f}%")

# LENS 3: ROBOTICS-SPECIFIC WASHOUT & EXIT RULES (all 90 2Y robotics waves + 23 C1 robotics days)
print("\n=== [LENS 3] 机器人专属洗盘规律与出货线对比 (2025-2026 90个机器人波段 vs C1 23笔) ===")
for lbl, ev_pairs in [("90个机器人波段", list(zip(ws_r2["l3_name"], ws_r2["buy_date"]))),
                      ("C1 23笔机器人能买日", list(zip(ssot[(ssot.c1_buy==True)&(ssot.l3_name_1.isin(ROBOT_SEGS))]["l3_name_1"], ssot[(ssot.c1_buy==True)&(ssot.l3_name_1.isin(ROBOT_SEGS))]["buy_date"])))]:
    evs = [eval_seg_from(s, dt2i[b]) for s, b in ev_pairs if b in dt2i]
    evs = pd.DataFrame([x for x in evs if x])
    print(f"  [{lbl}, n={len(evs)}]")
    for cn, col, hc, mc in [("1日破MA5","ma5_1","h5_1","mdd_m5"), ("连破2日MA5","ma5_2","h5_2","mdd_m5"),
                             ("连破2日MA10","ma10_2","h10_2","mdd_m10"), ("回撤8%止盈","dd8","h10_2","mdd_m10")]:
        arr = evs[col]; w = arr[arr>0]; l = arr[arr<=0]
        pf = w.mean()/abs(l.mean()) if len(w) and len(l) else 0
        print(f"    {cn:10}: 均收益={arr.mean():+5.2f}% 中位={arr.median():+5.2f}% 胜率={(arr>0).mean()*100:4.1f}% 盈亏比={pf:4.2f} 均持={evs[hc].mean():4.1f}天")
    big = evs[evs.pk25 >= 15]
    print(f"    大肉波段(峰值>=15%, n={len(big)}): 零阴线={big.zero_red.mean()*100:4.1f}% | 曾浮亏={big.dipped.mean()*100:4.1f}% | 挨单日<=-2%={big.big_red.mean()*100:4.1f}% | 连跌>=2天={big.consec2.mean()*100:4.1f}% | MA10-2d出货={big.ma10_2.mean():+5.1f}% vs 1日破MA5={big.ma5_1.mean():+5.1f}%")
print(f"\nDONE Step 2B in {time.time()-t0:.2f}s")
