#!/opt/homebrew/bin/python3.13
"""RD079 Full Audit for L1: 大消费新消费与大众食饮 (ALL 17 L3 segments, 210 stocks).
Tests Buwen's live 2026-12-21 Feishu blue notes (all 17 segments), defensive-day vs normal-day,
17 sub-sector ranking, washout/exit lines, and all 10 standard factors. Zero L5, zero PE/PB/PS."""
from __future__ import annotations
import json, re, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
L1_NAME = "大消费新消费与大众食饮"
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in raw["l1_segments"][L1_NAME]}
SEGS17 = sorted(seg_to_codes.keys())
code_to_seg = {c: s for s, cs in seg_to_codes.items() for c in cs}
c_codes = sorted(code_to_seg.keys()); c_set = set(c_codes)

# Sub-track ecosystem classification directly from Buwen's live 17-seg Feishu blue notes:
AGRI_YZ_SEGS = {"农业种业与农林粮油糖", "水产渔业与海洋水产", "谷子潮玩IP与新消费", "新型烟草HNB产业链"}
INST_FB_SEGS = set(SEGS17) - AGRI_YZ_SEGS  # 酒/乳/调/饮/零食/速冻/美妆/宠物/畜禽养殖/保健品/预调酒

# Exact 4-tier classification parsed from Buwen's live 2026-12-21 Feishu text (ALL 17 segments!)
TIER_A_INST = {
    "贵州茅台","泸州老窖","山西汾酒","洋河股份","迎驾贡酒","古井贡酒","今世缘",
    "青岛啤酒","燕京啤酒","妙可蓝多","伊利股份","新乳业","海天味业","安琪酵母","天味食品","中炬高新","涪陵榨菜","千禾味业","恒顺醋业","宝立食品","仲景食品","日辰股份",
    "承德露露","东鹏饮料","维维股份","洽洽食品","三只松鼠","万辰集团","巴比食品","广州酒家","双汇发展","安井食品",
    "若羽臣","丸美生物","上海家化","朗姿股份","稳健医疗","瑞普生物","中宠股份","乖宝宠物","天元宠物","佩蒂股份",
    "牧原股份","东瑞股份","温氏股份","巨星农牧","生物股份","海大集团","唐人神",
    "海南橡胶","隆平高科","北大荒","金龙鱼","百润股份","汤臣倍健","金达威",
}
TIER_B_YOUZI = {
    "金徽酒","水井坊","会稽山","古越龙山","金枫酒业","一鸣食品","阳光乳业","皇氏集团","贝因美","爱婴室",
    "安记食品","泉阳泉","欢乐家","香飘飘","均瑶健康","青岛食品","桂发祥","黑芝麻","好想你","良品铺子","海欣食品","福瑞达",
    "罗牛山","新五丰","金新农","天邦食品","金健米业","万向德农","新赛股份","京粮控股","福建金森","亚盛集团","敦煌种业","神农种业",
    "好当家","百洋股份","中水渔业","华宝股份","昆船智能","恒丰纸业",
}
TIER_D_BAD = {
    "兰州黄河","永顺泰","奥瑞金","宝钢包装","乐惠国际","海融科技","梅花生物","星湖科技","雪天盐业","莲花控股","佳隆股份",
    "养元饮品","紫江企业","佳禾食品","安德利","南侨食品","五芳斋","克明食品","味知香","惠发食品",
    "技源集团","仙乐健康","科拓生物","寿仙谷","百合股份","南京新百","新里程","悦心健康",
    "中粮科技","中粮糖业","新农开发","新疆冠农","苏垦农发","国投丰乐","农发种业","登海种业",
    "开创国际","大湖股份","獐子岛","粤海饲料","亚玛顿","实丰文化","万事利","创源股份","元隆雅图","广博股份","奥飞娱乐",
}
UNDERLINED_17 = {
    "贵州茅台","泸州老窖","山西汾酒","洋河股份","迎驾贡酒","古井贡酒","今世缘","金徽酒","水井坊",
    "青岛啤酒","燕京啤酒","会稽山","古越龙山","妙可蓝多","伊利股份","新乳业","一鸣食品","阳光乳业",
    "海天味业","安琪酵母","天味食品","安记食品","承德露露","东鹏饮料","泉阳泉","洽洽食品","三只松鼠","万辰集团","青岛食品",
    "巴比食品","广州酒家","双汇发展","海欣食品","若羽臣","丸美生物","上海家化","朗姿股份","福瑞达",
    "瑞普生物","中宠股份","牧原股份","东瑞股份","巨星农牧","生物股份","金新农","金健米业","万向德农","海南橡胶",
    "好当家","百洋股份","中水渔业","百润股份","华宝股份","昆船智能","恒丰纸业",
}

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
C_df = pd.DataFrame(C); PC = C_df.shift(1).to_numpy(np.float32)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(np.float32); MA10 = C_df.rolling(10, min_periods=10).mean().to_numpy(np.float32)
R20 = (C_df/C_df.shift(20)-1).to_numpy(np.float32); R60 = (C_df/C_df.shift(60)-1).to_numpy(np.float32)
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))

# Load CSI300 & SFC PIT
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
csi_r3 = pd.Series(csi_nav).pct_change(3).to_numpy()

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","name","is_st","amt_yi","amt_20d_mean","real_free_mcap_yi","fund_hold_pct_float"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2020-12-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
cd2nm = dict(zip(fc["code6"], fc["name"]))
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
def mkf(col, fill=np.nan, dt=np.float32):
    m = np.full((T,N), fill, dtype=dt); m[ri_f, ci_f] = fc[col].fillna(fill).to_numpy() if fill is not np.nan else fc[col].to_numpy(); return m
IS_ST=mkf("is_st",False,bool); AMT=mkf("amt_yi"); AMT20=mkf("amt_20d_mean"); FMCAP=mkf("real_free_mcap_yi"); FHOLD=mkf("fund_hold_pct_float")
VR5 = (pd.DataFrame(AMT).rolling(5, min_periods=3).mean() / pd.DataFrame(AMT20).replace(0, np.nan)).to_numpy(np.float32)

# Check which underlined stocks are missing from the 17 L3 pools!
in_pool_nms = set(cd2nm.values())
print("Feishu underlined stocks MISSING from 17 L3 pools:", sorted(UNDERLINED_17 - in_pool_nms))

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

# Build synthetic equal-weight QFQ track nav for all 17 segments & detect unified PIT wave starts (2Y + 5Y)
seg_info = {}
wave_events = []  # (ti, bi, seg, is_2y, is_defensive)
for seg in SEGS17:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j]
    if len(js) < 2: continue
    c_m, pc_m, o_m = C[:, js], PC[:, js], O[:, js]
    dr = np.nanmean(np.where((c_m>0)&(pc_m>0), c_m/pc_m-1.0, np.nan), axis=1)
    d1_oc = np.nanmean(np.where((c_m>0)&(o_m>0), c_m/o_m-1.0, np.nan), axis=1)
    nav = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))
    m5 = pd.Series(nav).rolling(5, min_periods=5).mean().to_numpy()
    m10 = pd.Series(nav).rolling(10, min_periods=10).mean().to_numpy()
    seg_info[seg] = (nav, dr, d1_oc, m5, m10, js)
    last_i = -99
    for i in range(10, T - 20):
        if not np.isfinite(dr[i]): continue
        r5p = nav[i-1]/nav[i-6] - 1.0
        if dr[i] >= 0.020 and r5p <= 0.05 and (i - last_i) >= 10:
            wave_events.append((i, i+1, seg, dts[i+1] >= "2025-01-01", bool(np.isfinite(csi_r3[i]) and csi_r3[i] <= -0.01)))
            last_i = i

# 1. Sub-sector 17 ranking & washout/exit comparison
COST_T, COST_S = 0.80, 1.20
def eval_seg(seg, bi):
    nav, dr, d1_oc, m5, m10, _ = seg_info[seg]
    nd = min(T, bi+25) - bi
    if nd < 5 or not np.isfinite(d1_oc[bi]): return None
    dly = [float(d1_oc[bi])] + [float(dr[bi+k]) if np.isfinite(dr[bi+k]) else 0.0 for k in range(1, nd)]
    cm, v = [], 1.0
    for x in dly: v *= (1.0+x); cm.append((v-1.0)*100.0)
    e51 = next((k for k in range(1, nd) if nav[bi+k]<m5[bi+k]), nd-1)
    e52 = next((k for k in range(2, nd) if nav[bi+k]<m5[bi+k] and nav[bi+k-1]<m5[bi+k-1]), nd-1)
    e102 = next((k for k in range(2, nd) if nav[bi+k]<m10[bi+k] and nav[bi+k-1]<m10[bi+k-1]), nd-1)
    c52 = (csi_nav[bi+e52]/csi_nav[max(0,bi-1)]-1)*100.0
    c102 = (csi_nav[bi+e102]/csi_nav[max(0,bi-1)]-1)*100.0
    return dict(d3=cm[2]-COST_T, d5=cm[4]-COST_T, d20=cm[min(19,nd-1)]-COST_T, pk=max(cm),
                m51=cm[e51]-COST_T, m52=cm[e52]-COST_T, m102=cm[e102]-COST_T, ex52=cm[e52]-COST_T-c52, ex102=cm[e102]-COST_T-c102)

print(f"\n=== [1] 大消费新消费与大众食饮 16 个多股细池排序 (2Y n={sum(x[3] for x in wave_events)} vs 5Y n={len(wave_events)}) ===")
srows = []
for seg in sorted(seg_info):
    e2 = pd.DataFrame([x for x in (eval_seg(seg, bi) for ti,bi,s,y,_ in wave_events if s==seg and y) if x])
    e5 = pd.DataFrame([x for x in (eval_seg(seg, bi) for ti,bi,s,y,_ in wave_events if s==seg) if x])
    if len(e2) < 2: continue
    srows.append(dict(seg=seg, grp="农游轨" if seg in AGRI_YZ_SEGS else "食饮轨", n2=len(e2),
                      d5=e2.d5.mean(), m51=e2.m51.mean(), m52=e2.m52.mean(), ex52=e2.ex52.mean(),
                      m102=e2.m102.mean(), pk=e2.pk.mean(), n5=len(e5), m52_5=e5.m52.mean(), ex52_5=e5.ex52.mean()))
for _, r in pd.DataFrame(srows).sort_values("m52", ascending=False).iterrows():
    print(f"  {r.seg:16} [{r.grp}] | 2Y(n={r.n2:2d}): D5={r.d5:+5.2f}% 1dMA5={r.m51:+5.2f}% 2dMA5={r.m52:+5.2f}%(超300:{r.ex52:+5.2f}%) 2dMA10={r.m102:+5.2f}% 峰={r.pk:4.1f}% | 5Y(n={r.n5:2d}): 2dMA5={r.m52_5:+5.2f}%(超300:{r.ex52_5:+5.2f}%)")

# 2. Stock-level audit on 2Y & 5Y waves: Buwen 4 Tiers + Defensive vs Normal + 10 Factors (STRICTLY inside liq>=20yi/1yi!)
s_rows = []
for ti, bi, seg, is2y, is_def in wave_events:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    mets = {}
    for j in js:
        o0 = float(O[bi, j]); nd = min(T, bi+20)-bi
        if nd < 5 or not np.isfinite(o0) or o0 <= 0: continue
        rr = (C[bi:bi+nd, j]/o0 - 1.0)*100.0
        if not np.isfinite(rr[4]): continue
        e51 = next((k for k in range(1, min(nd,15)) if C[bi+k,j]<MA5[bi+k,j]), min(nd-1,14))
        e52 = next((k for k in range(2, min(nd,15)) if C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]), min(nd-1,14))
        e102 = next((k for k in range(2, nd) if C[bi+k,j]<MA10[bi+k,j] and C[bi+k-1,j]<MA10[bi+k-1,j]), nd-1)
        mets[j] = (float(rr[4])-COST_S, float(rr[nd-1])-COST_S, float(rr[e51])-COST_S, float(rr[e52])-COST_S, float(rr[e102])-COST_S)
    if len(mets) < 3: continue
    sd5 = np.mean([v[0] for v in mets.values()]); sd20 = np.mean([v[1] for v in mets.values()]); sm52 = np.mean([v[3] for v in mets.values()])
    for j, v in mets.items():
        nm = cd2nm.get(cds[j], "")
        tier = "A_飞书机构核心" if nm in TIER_A_INST else ("B_飞书强游资标志" if nm in TIER_B_YOUZI else ("D_飞书垃圾跨界套人" if nm in TIER_D_BAD else "C_池内未提普通股"))
        s_rows.append(dict(yr=dts[bi][:4], is2y=int(is2y), is_def=int(is_def), seg=seg, grp="农游轨" if seg in AGRI_YZ_SEGS else "食饮轨",
                           nm=nm, tier=tier, ul=int(nm in UNDERLINED_17),
                           fm=float(FMCAP[ti,j]), a20=float(AMT20[ti,j]), vr5=float(VR5[ti,j]), gap=float(OGAP[bi,j]),
                           r20=float(R20[ti,j]), r60=float(R60[ti,j]), fh=float(FHOLD[ti,j]), zd60=int(ZD60[ti,j]), br120=int(BR120[ti,j]),
                           d5=v[0], d20=v[1], m51=v[2], m52=v[3], m102=v[4], ex5=v[0]-sd5, ex20=v[1]-sd20, exm52=v[3]-sm52))
sdf = pd.DataFrame(s_rows)
sdf_2y = sdf[sdf.is2y == 1]
sdf_liq = sdf_2y[(sdf_2y.fm >= 20) & (sdf_2y.a20 >= 1.0)]

print("\n=== [2A] 飞书4层名单对决 (全部17环节 · 近2年 vs 近5年 · 超同环节净超额) ===")
for lbl, df_x in [("近2年全量(2025-2026)", sdf_2y), ("近2年达流动性(>=20亿/1亿)", sdf_liq), ("近5年全量(2021-2026)", sdf)]:
    print(f"  -- {lbl} (n={len(df_x):,}) --")
    for k, g in df_x.groupby("tier"):
        g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
        print(f"    {k:16} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% 2dMA5超={g.exm52.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")

print("\n=== [2B] 检验Buwen总纲：防御日(沪深300三日<=-1%) vs 普通日 · 大票/机构核心 vs 游资 vs 杂毛 (近5年大样本) ===")
for df_lbl, df_x in [("防御日(大盘弱, 5Y)", sdf[sdf.is_def==1]), ("非防御普通日(5Y)", sdf[sdf.is_def==0])]:
    print(f"  -- {df_lbl} (n={len(df_x):,}) --")
    for lbl, m in [("A_飞书机构核心", df_x.tier=="A_飞书机构核心"), ("B_飞书强游资标志", df_x.tier=="B_飞书强游资标志"),
                   ("D_飞书垃圾跨界套人", df_x.tier=="D_飞书垃圾跨界套人"), ("大盘权重(>=150亿)", df_x.fm>=150), ("小盘(<50亿)", df_x.fm<50)]:
        g = df_x[m]
        if len(g) < 20: continue
        print(f"    {lbl:16} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% 2dMA5超={g.exm52.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | 胜率={(g.m52>0).mean()*100:4.1f}%")

print("\n=== [3] 达流动性池(>=20亿/1亿)内 10因子单因子方向核验 (2025-2026 · 食饮轨 vs 农游轨) ===")
for trk in ("食饮轨", "农游轨"):
    sub = sdf_liq[sdf_liq.grp == trk]
    print(f"  -- {trk} (达流动性 n={len(sub):,}) --")
    for lbl, m in [
        ("大票(>=150亿)", sub.fm>=150), ("中盘(40-150亿)", (sub.fm>=40)&(sub.fm<150)), ("中小盘(20-40亿)", sub.fm<40),
        ("竞价爆高开(>=+3%)", sub.gap>=3), ("竞价温和强(+0.5至+3%)", (sub.gap>=0.5)&(sub.gap<3)), ("竞价低开(<0%)", sub.gap<0),
        ("5日放量(VR5>=1.5x)", sub.vr5>=1.5), ("温和放量(1.0-1.5x)", (sub.vr5>=1.0)&(sub.vr5<1.5)), ("缩量(<1.0x)", sub.vr5<1.0),
        ("低位(R20<=0%)", sub.r20<=0), ("温和趋势(0-8%)", (sub.r20>0)&(sub.r20<0.08)), ("高位(R20>=+8%)", sub.r20>=0.08),
        ("研报密集(>=7篇)", sub.br120>=7), ("研报盲区(0篇)", sub.br120==0), ("星球低频(<=3天)", sub.zd60<=3), ("星球高频(>=15天)", sub.zd60>=15),
        ("飞书下划线核心", sub.ul==1), ("飞书A机构核心", sub.tier=="A_飞书机构核心"), ("飞书B强游资", sub.tier=="B_飞书强游资标志"), ("飞书D黑名单", sub.tier=="D_飞书垃圾跨界套人"),
    ]:
        g = sub[m]
        if len(g) < 12: continue
        g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
        print(f"    {lbl:18} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% 2dMA5超={g.exm52.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")
print(f"\nDONE RD079 17-seg Full Audit in {time.time()-t0:.2f}s")
