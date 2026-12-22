#!/opt/homebrew/bin/python3.13
"""RD079 Step 1A: Consumer 28 Sub-Sector Ranking + Sync-Rally Horse Race + Dual-Track Washout/Exit Rules.
Covers 2025-2026 (2Y) + 2021-2026 (5Y) + real CSI300 excess (D15). Zero legacy L5, zero PE/PB/PS."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
cons_l3_canon = set(ws[ws["group"] == "消费"]["l3_name"].unique().tolist())
seg_to_codes, seg_to_l1 = {}, {}
for l1, segs in raw["l1_segments"].items():
    for s in segs:
        if s["seg"] in cons_l3_canon and len(s["codes"]) >= 3:
            seg_to_codes[s["seg"]] = [str(c)[:6] for c in s["codes"]]
            seg_to_l1[s["seg"]] = l1
CONS_SEGS = sorted(seg_to_codes.keys())
c_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

YOUZI_SEGS = {"百货购物中心与新零售", "商超调改与生鲜连锁", "酒店连锁与餐饮服务", "景区演艺与冰雪旅游"}
INST_SEGS = set(CONS_SEGS) - YOUZI_SEGS

def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2020-11-01")
            .with_columns([pl.col("date").cast(pl.String).str.slice(0,10).alias("dt"), pl.col("ticker").cast(pl.String).str.slice(0,6).alias("code"),
                           pl.when(pl.col("qfq_factor").is_not_null()&(pl.col("qfq_factor")>0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq")])
            .filter(pl.col("code").is_in(c_codes)).with_columns([(pl.col("open")/pl.col("qfq")).alias("ao"), (pl.col("close")/pl.col("qfq")).alias("ac")])
            .select(["dt","code","ao","ac"]).collect(engine="streaming"))
ad = pl.concat([load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_daily.parquet"), load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")], how="vertical").unique(subset=["dt","code"], keep="first")
dts = sorted(ad["dt"].unique().to_list()); dt2i = {d:i for i,d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c:j for j,c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T,N), np.nan, np.float32); C = np.full((T,N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32); ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri,ci] = ad["ao"].to_numpy(); C[ri,ci] = ad["ac"].to_numpy()
PC = pd.DataFrame(C).shift(1).to_numpy(np.float32)

# Load REAL CSI300
csi_m = {}
df5 = pd.read_parquet(ROOT/"sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
dcol = next(c for c in df5.columns if "date" in c.lower() or c == "dt"); ccol = next(c for c in df5.columns if "close" in c.lower())
for d, v in zip(df5[dcol].astype(str).str.slice(0,10), df5[ccol]):
    if pd.notna(v) and float(v) > 0: csi_m[d] = float(v)
raw2 = json.loads((ROOT/"sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w5_astock2_track_alpha/csi300_2y_cache.json").read_text())
for d, v in (raw2.items() if isinstance(raw2, dict) else []):
    val = v.get("close") if isinstance(v, dict) else v
    if val and float(val) > 0: csi_m[str(d)[:10]] = float(val)
csi_nav = pd.Series([csi_m.get(d, np.nan) for d in dts], dtype=np.float64).ffill().bfill().to_numpy()

seg_info = {}
for seg in CONS_SEGS:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j]
    c_m, pc_m, o_m = C[:, js], PC[:, js], O[:, js]
    dr = np.nanmean(np.where((c_m>0)&(pc_m>0), c_m/pc_m-1.0, np.nan), axis=1)
    d1_oc = np.nanmean(np.where((c_m>0)&(o_m>0), c_m/o_m-1.0, np.nan), axis=1)
    nav = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))
    ma5 = pd.Series(nav).rolling(5, min_periods=5).mean().to_numpy()
    ma10 = pd.Series(nav).rolling(10, min_periods=10).mean().to_numpy()
    seg_info[seg] = (nav, dr, d1_oc, ma5, ma10, js)
all_dr = np.nanmean(np.vstack([seg_info[s][1] for s in CONS_SEGS]), axis=0)
all_nav = np.cumprod(1.0 + np.nan_to_num(all_dr, nan=0.0))
COST = 0.80

def eval_seg(seg: str, bi: int, max_d: int = 25):
    nav, dr, d1_oc, m5, m10, _ = seg_info[seg]
    nd = min(T, bi + max_d) - bi
    if nd < 5 or not np.isfinite(d1_oc[bi]): return None
    dly = [float(d1_oc[bi])] + [float(dr[bi+k]) if np.isfinite(dr[bi+k]) else 0.0 for k in range(1, nd)]
    cm, v = [], 1.0
    for x in dly: v *= (1.0 + x); cm.append((v - 1.0) * 100.0)
    ek5_1 = next((k for k in range(1, nd) if nav[bi+k] < m5[bi+k]), nd - 1)
    ek5_2 = next((k for k in range(2, nd) if nav[bi+k] < m5[bi+k] and nav[bi+k-1] < m5[bi+k-1]), nd - 1)
    ek10_2 = next((k for k in range(2, nd) if nav[bi+k] < m10[bi+k] and nav[bi+k-1] < m10[bi+k-1]), nd - 1)
    ek_dd6 = ek_dd8 = nd - 1; rpk = 1.0
    for k in range(nd):
        nv = 1.0 + cm[k]/100.0
        if nv > rpk: rpk = nv
        if k >= 1 and ek_dd6 == nd - 1 and nv/rpk - 1.0 <= -0.06: ek_dd6 = k
        if k >= 1 and ek_dd8 == nd - 1 and nv/rpk - 1.0 <= -0.08: ek_dd8 = k
    csi_m5 = (csi_nav[bi+ek5_2] / csi_nav[max(0, bi-1)] - 1.0) * 100.0
    csi_m10 = (csi_nav[bi+ek10_2] / csi_nav[max(0, bi-1)] - 1.0) * 100.0
    pk_i = int(np.argmax(cm[:ek10_2+1]))
    pre_d, pre_c = dly[:pk_i+1], cm[:pk_i+1]
    max_cr = cur = 0
    for x in pre_d:
        if x < 0: cur += 1; max_cr = max(max_cr, cur)
        else: cur = 0
    return dict(
        d3=cm[2]-COST, d5=cm[4]-COST, d10=cm[min(9,nd-1)]-COST, d20=cm[min(19,nd-1)]-COST,
        pk25=max(cm), ma5_1=cm[ek5_1]-COST, ma5_2=cm[ek5_2]-COST, ma10_2=cm[ek10_2]-COST,
        dd6=cm[ek_dd6]-COST, dd8=cm[ek_dd8]-COST,
        h5_1=ek5_1+1, h5_2=ek5_2+1, h10_2=ek10_2+1,
        ex300_m5=cm[ek5_2]-COST-csi_m5, ex300_m10=cm[ek10_2]-COST-csi_m10,
        dipped=int(any(x<0 for x in pre_c)), big_red=int(any(x<=-0.02 for x in pre_d)),
        consec2=int(max_cr>=2), zero_red=int(all(x>=0 for x in pre_d))
    )

# 1. Consumer Sub-Sector Ranking on own wave starts (2Y vs 5Y, with REAL CSI300 excess)
ws_c5 = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(CONS_SEGS))].copy()
ws_c2 = ws_c5[ws_c5["trade_date"] >= "2025-01-01"].copy()
print(f"=== [LENS 1] 大消费 {len(CONS_SEGS)} 个子板块独立波段质量排序 (2025-2026 n={len(ws_c2)} vs 5Y n={len(ws_c5)}) ===")
rows = []
for seg in CONS_SEGS:
    r2 = [eval_seg(seg, dt2i[b]) for b in ws_c2[ws_c2.l3_name==seg]["buy_date"] if b in dt2i]
    r5 = [eval_seg(seg, dt2i[b]) for b in ws_c5[ws_c5.l3_name==seg]["buy_date"] if b in dt2i]
    d2 = pd.DataFrame([x for x in r2 if x]); d5 = pd.DataFrame([x for x in r5 if x])
    if len(d2) < 2: continue
    rows.append(dict(seg=seg, grp="游资轨" if seg in YOUZI_SEGS else "机构轨", n2=len(d2),
                     d5=d2.d5.mean(), m5=d2.ma5_2.mean(), m10=d2.ma10_2.mean(), ex10=d2.ex300_m10.mean(),
                     pk=d2.pk25.mean(), wr=(d2.ma10_2>0).mean()*100, n5=len(d5),
                     m10_5=d5.ma10_2.mean() if len(d5) else np.nan, ex10_5=d5.ex300_m10.mean() if len(d5) else np.nan))
for _, r in pd.DataFrame(rows).sort_values("m10", ascending=False).iterrows():
    print(f"  {r.seg:16} [{r.grp}] | 2Y(n={r.n2:2d}): D5={r.d5:+5.2f}% MA5-2={r.m5:+5.2f}% MA10-2={r.m10:+5.2f}%(超300:{r.ex10:+5.2f}%) 峰={r.pk:4.1f}% | 5Y(n={r.n5:2d}): MA10-2={r.m10_5:+5.2f}%(超300:{r.ex10_5:+5.2f}%)")

# 2. Sync Consumer Rally Horse Race (whole Consumer daily >=+1.8% & prev5d <=+4%, cooldown 10d)
sync2, sync5 = [], []
last_i = -99
for i in range(10, T - 20):
    r5_prev = all_nav[i-1] / all_nav[i-6] - 1.0
    if all_dr[i] >= 0.018 and r5_prev <= 0.04 and (i - last_i) >= 10:
        bdt = dts[i+1]; sync5.append(bdt)
        if bdt >= "2025-01-01": sync2.append(bdt)
        last_i = i

for lbl, blist in [(f"2Y 消费全板块共振启动日同日赛马 (n={len(sync2)})", sync2), (f"5Y 消费全板块共振启动日同日赛马 (n={len(sync5)})", sync5)]:
    print(f"\n=== [LENS 2] {lbl} ===")
    hr = {s: [] for s in CONS_SEGS}; top5 = {s: 0 for s in CONS_SEGS}
    for bdt in blist:
        if bdt not in dt2i: continue
        bi = dt2i[bdt]; drs = {}
        for s in CONS_SEGS:
            ev = eval_seg(s, bi)
            if ev: hr[s].append(ev); drs[s] = ev["d20"]
        for s, _ in sorted(drs.items(), key=lambda x: -x[1])[:5]: top5[s] += 1
    rs = []
    for s in CONS_SEGS:
        df_s = pd.DataFrame(hr[s])
        if df_s.empty: continue
        rs.append(dict(seg=s, grp="游" if s in YOUZI_SEGS else "机", d5=df_s.d5.mean(), d10=df_s.d10.mean(), d20=df_s.d20.mean(),
                       m5=df_s.ma5_2.mean(), m10=df_s.ma10_2.mean(), pk=df_s.pk25.mean(), t5=top5[s]/max(1,len(blist))*100))
    rdf = pd.DataFrame(rs).sort_values("d20", ascending=False)
    for _, r in pd.concat([rdf.head(10), rdf.tail(6)]).iterrows():
        print(f"  {r.seg:16} [{r.grp}] | D5={r.d5:+5.2f}% D10={r.d10:+5.2f}% D20={r.d20:+5.2f}% | MA5-2={r.m5:+5.2f}% MA10-2={r.m10:+5.2f}% 峰={r.pk:4.1f}% | 进前5={r.t5:4.1f}%")

# 3. Consumer Washout & Exit Rules: ALL vs Institution-Track vs Youzi-Track!
print("\n=== [LENS 3] 大消费专属洗盘与出货线：全消费 vs 机构消费轨 vs 游资消费轨 (2025-2026) ===")
for lbl, seg_set in [("全部消费(28环节)", set(CONS_SEGS)), ("机构消费轨(食饮酒乳调美妆家电等)", INST_SEGS), ("游资消费轨(百货/商超/酒店餐饮/景区)", YOUZI_SEGS)]:
    sub = ws_c2[ws_c2.l3_name.isin(seg_set)]
    evs = pd.DataFrame([x for x in (eval_seg(s, dt2i[b]) for s, b in zip(sub.l3_name, sub.buy_date) if b in dt2i) if x])
    print(f"  [{lbl}, n={len(evs)}]")
    for cn, col, hc in [("D3快走","d3","h5_1"), ("D5快走","d5","h5_1"), ("1日破MA5","ma5_1","h5_1"), ("连破2日MA5","ma5_2","h5_2"),
                        ("连破2日MA10","ma10_2","h10_2"), ("回撤6%止盈","dd6","h10_2"), ("回撤8%止盈","dd8","h10_2")]:
        a = evs[col]; w, l = a[a>0], a[a<=0]; pf = w.mean()/abs(l.mean()) if len(w) and len(l) else 0
        print(f"    {cn:10}: 均={a.mean():+5.2f}% 中位={a.median():+5.2f}% 胜={(a>0).mean()*100:4.1f}% 盈亏比={pf:4.2f} 均持={evs[hc].mean():4.1f}d")
    big = evs[evs.pk25 >= 10]
    if len(big):
        print(f"    大肉(峰值>=10%, n={len(big)}): 零阴线={big.zero_red.mean()*100:4.1f}% 曾浮亏={big.dipped.mean()*100:4.1f}% 大砸={big.big_red.mean()*100:4.1f}% 连跌2d={big.consec2.mean()*100:4.1f}% | MA10-2={big.ma10_2.mean():+5.1f}% vs MA5-2={big.ma5_2.mean():+5.1f}% vs 1dMA5={big.ma5_1.mean():+5.1f}%")
print(f"\nDONE Consumer Step 1A in {time.time()-t0:.2f}s")
