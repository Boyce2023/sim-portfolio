#!/opt/homebrew/bin/python3.13
"""RD081 Audit: L1 家电家居与轻工纺服出海 (7 L3 segments, 4 appliance segments freshly reviewed by Buwen in Feishu).
Tests 7-seg ranking, washout/exit lines, Buwen Feishu tiers (brand/overseas vs OEM/decoupled), and 10 factors (2Y + 5Y + 5m VWAP)."""
from __future__ import annotations
import json, re, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
L1_NAME = "家电家居与轻工纺服出海"
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in raw["l1_segments"][L1_NAME]}
SEGS7 = sorted(seg_to_codes.keys())
c_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
REV4 = {"白电与冰洗空调", "黑电与智能显示", "扫地机与清洁电器", "厨房与创意小家电"}

# Exact tiers from Buwen's live 2026-12-21 Feishu blue notes for the 4 reviewed appliance segments!
FS_UNDERLINED = {"海尔智家", "海信家电", "长虹美菱", "海信视像", "极米科技", "石头科技", "科沃斯", "九阳股份", "小熊电器"}
FS_INST_CORE = {
    "海尔智家", "美的集团", "格力电器", "海信家电", "TCL智家",
    "海信视像", "极米科技", "兆驰股份", "诺瓦星云", "冠捷科技",
    "石头科技", "科沃斯",
    "飞科电器", "苏泊尔", "老板电器", "新宝股份", "德尔玛", "惠康科技",
}
FS_YOUZI_CORE = {"长虹美菱", "艾比森", "视源股份", "康冠科技", "九阳股份", "小熊电器"}
FS_BAD_OEM = {"欧圣电气", "莱克电气", "富佳股份", "春光科技", "奥佳华", "华帝股份", "火星人", "比依股份", "浙江美大", "北鼎股份", "万和电气"}

def load_px(p: Path):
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
C_df = pd.DataFrame(C); PC = C_df.shift(1).to_numpy(np.float32)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(np.float32); MA10 = C_df.rolling(10, min_periods=10).mean().to_numpy(np.float32)
R20 = (C_df/C_df.shift(20)-1).to_numpy(np.float32); R60 = (C_df/C_df.shift(60)-1).to_numpy(np.float32)
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))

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

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","name","is_st","amt_yi","amt_20d_mean","real_free_mcap_yi","fund_hold_pct_float"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2020-12-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
cd2nm = dict(zip(fc["code6"], fc["name"]))
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
def mkf(col, fill=np.nan, dt=np.float32):
    m = np.full((T,N), fill, dtype=dt); m[ri_f, ci_f] = fc[col].fillna(fill).to_numpy() if fill is not np.nan else fc[col].to_numpy(); return m
IS_ST=mkf("is_st",False,bool); AMT=mkf("amt_yi"); AMT20=mkf("amt_20d_mean"); FMCAP=mkf("real_free_mcap_yi"); FHOLD=mkf("fund_hold_pct_float")
VR5 = (pd.DataFrame(AMT).rolling(5, min_periods=3).mean() / pd.DataFrame(AMT20).replace(0, np.nan)).to_numpy(np.float32)
def rp(m, w):
    c = np.cumsum(m, axis=0); o = np.zeros_like(m); o[1:] = c[:-1]; o[w+1:] -= c[:-(w+1)]; return o
zf = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet").select(["trade_date","code6","eod_indep_cnt"]).filter((pl.col("trade_date")>="2024-10-01")&pl.col("code6").is_in(cds)).collect(engine="streaming").to_pandas()
zf = zf[zf["trade_date"].isin(dt2i)&zf["code6"].isin(cd2j)]
ZH = np.zeros((T,N), np.int16); ZH[zf["trade_date"].map(dt2i), zf["code6"].map(cd2j)] = (zf["eod_indep_cnt"].fillna(0)>0).astype(np.int16)
ZD60 = rp(ZH, 60)
br = pl.scan_parquet(ROOT/"sim-portfolio/data/a_broker_reports_5y_pit.parquet").select(["publish_date","code"]).filter(pl.col("code").is_in(cds)).collect(engine="streaming")
BRD = np.zeros((T,N), np.int16)
for iv, c in zip(np.searchsorted(np.array(dts), np.array(br["publish_date"].to_list()), side="left"), br["code"].to_list()):
    if 0<=iv<T and c in cd2j: BRD[iv, cd2j[c]] += 1
BR120 = rp(BRD, 120)
print("Feishu underlined missing from 7 L3 pools:", sorted(FS_UNDERLINED - set(cd2nm.values())))

# 1. Detect unified PIT wave starts on all 6 multi-stock L3s (2Y & 5Y)
seg_info = {}; waves = []
for seg in SEGS7:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j]
    if len(js) < 2: continue
    dr = np.nanmean(np.where((C[:,js]>0)&(PC[:,js]>0), C[:,js]/PC[:,js]-1.0, np.nan), axis=1)
    d1 = np.nanmean(np.where((C[:,js]>0)&(O[:,js]>0), C[:,js]/O[:,js]-1.0, np.nan), axis=1)
    nav = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))
    m5 = pd.Series(nav).rolling(5, min_periods=5).mean().to_numpy()
    m10 = pd.Series(nav).rolling(10, min_periods=10).mean().to_numpy()
    seg_info[seg] = (nav, dr, d1, m5, m10, js)
    last_i = -99
    for i in range(10, T - 20):
        if not np.isfinite(dr[i]): continue
        if dr[i] >= 0.020 and (nav[i-1]/nav[i-6]-1.0) <= 0.05 and (i - last_i) >= 10:
            waves.append((i, i+1, seg, dts[i+1] >= "2025-01-01"))
            last_i = i

COST_T, COST_S = 0.80, 1.20
def eval_seg(seg, bi):
    nav, dr, d1, m5, m10, _ = seg_info[seg]; nd = min(T, bi+25)-bi
    if nd < 5 or not np.isfinite(d1[bi]): return None
    dly = [float(d1[bi])] + [float(dr[bi+k]) if np.isfinite(dr[bi+k]) else 0.0 for k in range(1, nd)]
    cm, v = [], 1.0
    for x in dly: v *= (1.0+x); cm.append((v-1.0)*100.0)
    e51 = next((k for k in range(1, nd) if nav[bi+k]<m5[bi+k]), nd-1)
    e52 = next((k for k in range(2, nd) if nav[bi+k]<m5[bi+k] and nav[bi+k-1]<m5[bi+k-1]), nd-1)
    e102 = next((k for k in range(2, nd) if nav[bi+k]<m10[bi+k] and nav[bi+k-1]<m10[bi+k-1]), nd-1)
    c52 = (csi_nav[bi+e52]/csi_nav[max(0,bi-1)]-1)*100.0
    c102 = (csi_nav[bi+e102]/csi_nav[max(0,bi-1)]-1)*100.0
    return dict(d5=cm[4]-COST_T, d20=cm[min(19,nd-1)]-COST_T, pk=max(cm), m51=cm[e51]-COST_T,
                m52=cm[e52]-COST_T, m102=cm[e102]-COST_T, ex52=cm[e52]-COST_T-c52, ex102=cm[e102]-COST_T-c102)

print(f"\n=== [1] 家电家居与轻工纺服出海 6个多股细池排序 + 洗盘出货线 (2Y n={sum(x[3] for x in waves)} vs 5Y n={len(waves)}) ===")
for seg in sorted(seg_info):
    e2 = pd.DataFrame([x for x in (eval_seg(seg, bi) for ti,bi,s,y in waves if s==seg and y) if x])
    e5 = pd.DataFrame([x for x in (eval_seg(seg, bi) for ti,bi,s,y in waves if s==seg) if x])
    print(f"  {seg:16} | 2Y(n={len(e2):2d}): D5={e2.d5.mean():+5.2f}% 1dMA5={e2.m51.mean():+5.2f}% 2dMA5={e2.m52.mean():+5.2f}%(超300:{e2.ex52.mean():+5.2f}%) 2dMA10={e2.m102.mean():+5.2f}%(超300:{e2.ex102.mean():+5.2f}%) 峰={e2.pk.mean():4.1f}% | 5Y(n={len(e5):2d}): 2dMA5={e5.m52.mean():+5.2f}% 2dMA10={e5.m102.mean():+5.2f}%")

# 2. Stock-level 10-factor & Feishu-tier audit (2Y & 5Y, strictly liquid >=20yi/1yi!)
rows = []
for ti, bi, seg, is2y in waves:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    mets = {}
    for j in js:
        o0 = float(O[bi, j]); nd = min(T, bi+20)-bi
        if nd < 5 or not np.isfinite(o0) or o0 <= 0: continue
        rr = (C[bi:bi+nd, j]/o0 - 1.0)*100.0
        if not np.isfinite(rr[4]): continue
        e52 = next((k for k in range(2, min(nd,15)) if C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]), min(nd-1,14))
        e102 = next((k for k in range(2, nd) if C[bi+k,j]<MA10[bi+k,j] and C[bi+k-1,j]<MA10[bi+k-1,j]), nd-1)
        mets[j] = (float(rr[4])-COST_S, float(rr[nd-1])-COST_S, float(rr[e52])-COST_S, float(rr[e102])-COST_S)
    if len(mets) < 3: continue
    sd5 = np.mean([v[0] for v in mets.values()]); sd20 = np.mean([v[1] for v in mets.values()])
    sm52 = np.mean([v[2] for v in mets.values()]); sm102 = np.mean([v[3] for v in mets.values()])
    for j, v in mets.items():
        nm = cd2nm.get(cds[j], "")
        tier = "A_飞书品牌机构核心" if nm in FS_INST_CORE else ("B_飞书游资核心" if nm in FS_YOUZI_CORE else ("D_飞书代工边缘黑名单" if nm in FS_BAD_OEM else "C_未提/未审池内股"))
        rows.append(dict(yr=dts[bi][:4], is2y=int(is2y), seg=seg, in4=int(seg in REV4), is_kit=int(seg=="厨房与创意小家电"),
                         nm=nm, tier=tier, ul=int(nm in FS_UNDERLINED),
                         fm=float(FMCAP[ti,j]), a20=float(AMT20[ti,j]), vr5=float(VR5[ti,j]), gap=float(OGAP[bi,j]),
                         r20=float(R20[ti,j]), r60=float(R60[ti,j]), fh=float(FHOLD[ti,j]), zd60=int(ZD60[ti,j]), br120=int(BR120[ti,j]),
                         ex5=v[0]-sd5, ex20=v[1]-sd20, exm5=v[2]-sm52, exm10=v[3]-sm102))
sdf = pd.DataFrame(rows)
s2_4 = sdf[(sdf.is2y==1) & (sdf.in4==1)]
s2_4_liq = s2_4[(s2_4.fm>=20) & (s2_4.a20>=1.0)]
s2_all_liq = sdf[(sdf.is2y==1) & (sdf.fm>=20) & (sdf.a20>=1.0)]

print("\n=== [2] 已审阅 4 个家电环节：飞书 4 层名单对决 (2Y 达流动性 vs 5Y 全量) ===")
for lbl, dx in [("2Y 已审4环节达流动性", s2_4_liq), ("5Y 已审4环节全量", sdf[sdf.in4==1])]:
    print(f"  -- {lbl} (n={len(dx)}) --")
    for k, g in dx.groupby("tier"):
        g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
        print(f"    {k:18} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% 2dMA5超={g.exm5.mean():+5.2f}% 2dMA10超={g.exm10.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")

print("\n=== [3] 家电家居全 7 环节达流动性池 (>=20亿/1亿, 2Y n=%d) 10因子单因子扫方向 ===" % len(s2_all_liq))
for lbl, m in [
    ("大票权重(>=150亿)", s2_all_liq.fm>=150), ("中盘(40-150亿)", (s2_all_liq.fm>=40)&(s2_all_liq.fm<150)), ("中小盘(20-40亿)", s2_all_liq.fm<40),
    ("竞价强高开(>=+2%)", s2_all_liq.gap>=2), ("竞价温和(0至+2%)", (s2_all_liq.gap>=0)&(s2_all_liq.gap<2)), ("竞价低开(<0%)", s2_all_liq.gap<0),
    ("5日放量(VR5>=1.5x)", s2_all_liq.vr5>=1.5), ("温和放量(1.0-1.5x)", (s2_all_liq.vr5>=1.0)&(s2_all_liq.vr5<1.5)), ("缩量(<1.0x)", s2_all_liq.vr5<1.0),
    ("低位(R20<=0%)", s2_all_liq.r20<=0), ("温和(0-8%)", (s2_all_liq.r20>0)&(s2_all_liq.r20<0.08)), ("高位(R20>=+8%)", s2_all_liq.r20>=0.08),
    ("研报密集(>=7篇)", s2_all_liq.br120>=7), ("研报盲区(0篇)", s2_all_liq.br120==0), ("星球高频(>=15天)", s2_all_liq.zd60>=15), ("星球低频(<=3天)", s2_all_liq.zd60<=3),
    ("公募重仓(>=10%)", s2_all_liq.fh>=10), ("无公募(<2%)", s2_all_liq.fh<2), ("飞书下划线核心(4环节)", s2_all_liq.ul==1),
]:
    g = s2_all_liq[m]
    if len(g) < 12: continue
    g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
    print(f"  {lbl:18} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% 2dMA5超={g.exm5.mean():+5.2f}% 2dMA10超={g.exm10.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")

# 3. Appliance-specific ZSXQ catalysts (overseas/export vs trade-in policy vs earnings)
RX_OV = re.compile(r"出海|海外|北美|欧洲|东南亚|全球份额|关税缓和|降关税|跨境|外销", re.I)
RX_POL = re.compile(r"以旧换新|国补|补贴|家电下乡|消费券", re.I)
RX_ERN = re.compile(r"分红|回购|股息|业绩预告|净利润|超预期|毛利率", re.I)
zdf = (pl.scan_parquet(ROOT/"sim-portfolio/data/zsxq_unified_ssot_pit.parquet")
       .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("n_pit_tickers") > 0))
       .select(["eod_trade_date","preopen_trade_date","n_pit_tickers","pit_listed_tickers","full_clean_text"]).collect(engine="streaming"))
c_set = set(cds); all_nms = set(cd2nm.values()); zev = {}
for r in zdf.iter_rows(named=True):
    tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in c_set]
    if not tks: continue
    bdt = r["preopen_trade_date"] or (dts[np.searchsorted(dts, r["eod_trade_date"], side="right")] if np.searchsorted(dts, r["eod_trade_date"], side="right") < T else "")
    if bdt not in dt2i: continue
    txt = r["full_clean_text"] or ""; ntk = int(r["n_pit_tickers"])
    for c in set(tks):
        nm = cd2nm.get(c, "")
        if ntk <= 3: snip = txt
        else:
            lns = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
            good = [ln for ln in lns if sum(1 for x in all_nms if x in ln) <= 2]
            if not good: continue
            snip = " ".join(good)
        d = zev.setdefault((bdt, c), dict(ov=0, pol=0, ern=0))
        if RX_OV.search(snip): d["ov"] = 1
        if RX_POL.search(snip): d["pol"] = 1
        if RX_ERN.search(snip): d["ern"] = 1
jd_dr = np.nanmean(np.where((C>0)&(PC>0), C/PC-1.0, np.nan), axis=1); jd_oc = np.nanmean(np.where((C>0)&(O>0), C/O-1.0, np.nan), axis=1)
cr = []
for (bdt, c), d in sorted(zev.items()):
    bi, j = dt2i[bdt], cd2j[c]
    if unbuy[bi,j] or IS_ST[max(0,bi-1),j] or not (np.isfinite(FMCAP[max(0,bi-1),j]) and FMCAP[max(0,bi-1),j]>=20 and np.isfinite(AMT20[max(0,bi-1),j]) and AMT20[max(0,bi-1),j]>=1.0): continue
    nd = min(T, bi+20)-bi
    if nd < 5: continue
    rr = (C[bi:bi+nd, j]/O[bi,j] - 1.0)*100.0
    v = 1.0 + jd_oc[bi]; bc = [(v-1)*100]
    for k in range(1, nd): v *= (1.0 + (jd_dr[bi+k] if np.isfinite(jd_dr[bi+k]) else 0.0)); bc.append((v-1)*100)
    cr.append(dict(yr=bdt[:4], ex5=float(rr[4])-bc[4], ex20=float(rr[nd-1])-bc[nd-1], d20=float(rr[nd-1])-COST_S, **d))
cdf = pd.DataFrame(cr)
print(f"\n=== [4] 家电家居去串词基本面催化实测 (n={len(cdf)}) ===")
for lbl, m in [("出海/海外份额/外销", cdf.ov==1), ("分红/回购/业绩超预期", cdf.ern==1), ("以旧换新/国补政策", cdf.pol==1), ("无上述词(纯轮动)", (cdf.ov==0)&(cdf.ern==0)&(cdf.pol==0))]:
    g = cdf[m]; g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
    print(f"  {lbl:20} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% D20={g.d20.mean():+5.2f}%(超{g.ex20.mean():+5.2f}%) | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")
print(f"\nDONE RD081 in {time.time()-t0:.2f}s")
