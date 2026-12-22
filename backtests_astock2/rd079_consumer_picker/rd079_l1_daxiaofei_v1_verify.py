#!/opt/homebrew/bin/python3.13
"""RD079 Final Verify: L1 大消费新消费与大众食饮 (17 segments) 10-Factor Plugin V1.
Validates Top-1 & Top-3 on all 340 2Y (2025-2026) waves + 120 bps + real 5m VWAP + 2026 concrete picks."""
from __future__ import annotations
import json, re, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
L1_NAME = "大消费新消费与大众食饮"
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in raw["l1_segments"][L1_NAME]}
SEGS17 = sorted(seg_to_codes.keys())
c_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
AGRI_YZ_SEGS = {"农业种业与农林粮油糖", "水产渔业与海洋水产", "谷子潮玩IP与新消费", "新型烟草HNB产业链"}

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

def load_px(p: Path):
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2024-06-01")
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
C_df = pd.DataFrame(C); PC = C_df.shift(1).to_numpy(np.float32); MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(np.float32)
R20 = (C_df/C_df.shift(20)-1).to_numpy(np.float32); OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","name","is_st","amt_yi","amt_20d_mean","real_free_mcap_yi"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2024-09-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
cd2nm = dict(zip(fc["code6"], fc["name"]))
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
def mkf(col, fill=np.nan, dt=np.float32):
    m = np.full((T,N), fill, dtype=dt); m[ri_f, ci_f] = fc[col].fillna(fill).to_numpy() if fill is not np.nan else fc[col].to_numpy(); return m
IS_ST=mkf("is_st",False,bool); AMT=mkf("amt_yi"); AMT20=mkf("amt_20d_mean"); FMCAP=mkf("real_free_mcap_yi")
VR5 = (pd.DataFrame(AMT).rolling(5, min_periods=3).mean() / pd.DataFrame(AMT20).replace(0, np.nan)).to_numpy(np.float32)
def rp(m, w):
    c = np.cumsum(m, axis=0); o = np.zeros_like(m); o[1:] = c[:-1]; o[w+1:] -= c[:-(w+1)]; return o
zf = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet").select(["trade_date","code6","eod_indep_cnt"]).filter((pl.col("trade_date")>="2024-10-01")&pl.col("code6").is_in(cds)).collect(engine="streaming").to_pandas()
zf = zf[zf["trade_date"].isin(dt2i)&zf["code6"].isin(cd2j)]
ZH = np.zeros((T,N), np.int16); ZH[zf["trade_date"].map(dt2i), zf["code6"].map(cd2j)] = (zf["eod_indep_cnt"].fillna(0)>0).astype(np.int16)
ZD60 = rp(ZH, 60)

wh = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
b_list = [pl.scan_parquet(wh/f"{c}.parquet").filter(pl.col("hhmm_int")==935).select(["c6","date","open","high","low","close","volume","amount"]).collect() for c in cds if (wh/f"{c}.parquet").exists()]
b935 = pl.concat(b_list, how="vertical").unique(subset=["c6","date"], keep="first").to_pandas() if b_list else pd.DataFrame()
b935_map = {(r.c6, r.date): r for r in b935.itertuples(index=False)} if len(b935) else {}
FRIC = 1.20

# Detect unified PIT wave starts on all 16 multi-stock L3s (2025-2026)
waves = []
for seg in SEGS17:
    js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j]
    if len(js) < 2: continue
    dr = np.nanmean(np.where((C[:,js]>0)&(PC[:,js]>0), C[:,js]/PC[:,js]-1.0, np.nan), axis=1)
    nav = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))
    last_i = -99
    for i in range(10, T - 20):
        if not np.isfinite(dr[i]): continue
        if dr[i] >= 0.020 and (nav[i-1]/nav[i-6]-1.0) <= 0.05 and (i - last_i) >= 10 and dts[i+1] >= "2025-01-01":
            waves.append((i, i+1, seg))
            last_i = i

# Clean 45d PIT Consumer catalysts (price-hike/pig/futures, dividend/earnings, policy trap)
RX_PRC = re.compile(r"提价|涨价|调价|原奶|奶价|成本下降|降本|猪价|能繁母猪|橡胶期货|农产品涨价|出海产能", re.I)
RX_DIV = re.compile(r"分红|回购|股息|业绩预告|净利润|超预期|扭亏|去库|批价", re.I)
RX_POL = re.compile(r"消费券|国补|以旧换新|补贴|促消费|生育|育儿|免税", re.I)
zdf = (pl.scan_parquet(ROOT/"sim-portfolio/data/zsxq_unified_ssot_pit.parquet")
       .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("n_pit_tickers") > 0))
       .select(["eod_trade_date","n_pit_tickers","pit_listed_tickers","full_clean_text"]).collect(engine="streaming"))
c_set = set(cds); all_nms = set(cd2nm.values())
C_PRC = np.zeros((T,N), np.int16); C_DIV = np.zeros((T,N), np.int16); C_POL = np.zeros((T,N), np.int16)
for r in zdf.iter_rows(named=True):
    tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in c_set]
    if not tks or r["eod_trade_date"] not in dt2i: continue
    ti = dt2i[r["eod_trade_date"]]; txt = r["full_clean_text"] or ""; ntk = int(r["n_pit_tickers"])
    for c in set(tks):
        nm = cd2nm.get(c, "")
        if ntk <= 3: snip = txt
        else:
            lns = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
            good = [ln for ln in lns if sum(1 for x in all_nms if x in ln) <= 2]
            if not good: continue
            snip = " ".join(good)
        j = cd2j[c]
        if RX_PRC.search(snip): C_PRC[ti, j] = 1
        if RX_DIV.search(snip): C_DIV[ti, j] = 1
        if RX_POL.search(snip): C_POL[ti, j] = 1
PRC30 = rp(C_PRC, 30); DIV30 = rp(C_DIV, 30); POL30 = rp(C_POL, 30)

def rk(x, asc=True): return pd.Series(x).rank(ascending=asc, pct=True).fillna(0.5).to_numpy(dtype=np.float64)

def ev_js(jlist, bi, is_yz: bool, use_vwap: bool = False):
    o0 = O[bi, jlist].copy(); bdt = dts[bi]
    if use_vwap:
        for ki, j in enumerate(jlist):
            bar = b935_map.get((cds[j], bdt))
            if bar is not None and bar.open > 0:
                vw = (bar.amount/bar.volume) if (bar.volume>0 and bar.amount>0) else (bar.open+bar.high+bar.low+bar.close)/4.0
                if not (0.75*bar.open <= vw <= 1.25*bar.open): vw = (bar.open+bar.high+bar.low+bar.close)/4.0
                o0[ki] = o0[ki] * (vw / bar.open)
    end = min(T, bi+20); nd = end-bi; ck = C[bi:end, jlist]
    rm = np.where((ck>0)&np.isfinite(ck), (ck/o0[None,:]-1)*100.0, np.nan)
    cv = np.nanmean(rm, axis=1)
    if not np.isfinite(cv).any(): return None
    d5 = float(cv[min(4,nd-1)])-FRIC; d20 = float(cv[nd-1])-FRIC
    nd15 = min(T, bi+15)-bi; ex = []
    for ci_k, j in enumerate(jlist):
        if is_yz:
            ek = next((k for k in range(1, nd15) if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and C[bi+k,j]<MA5[bi+k,j]), nd15-1)
        else:
            ek = next((k for k in range(2, nd15) if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]), nd15-1)
        if np.isfinite(rm[ek, ci_k]): ex.append(float(rm[ek, ci_k])-FRIC)
    return (d5, d20, float(np.mean(ex))) if ex else None

def eval_v1(topk: int, use_vwap: bool = False):
    rows = []
    for ti, bi, seg in waves:
        is_yz = seg in AGRI_YZ_SEGS
        js = [cd2j[c] for c in seg_to_codes[seg] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
        if len(js) < 3: continue
        b = ev_js(js, bi, is_yz, False)
        if b is None: continue
        ja = np.array(js, np.int32)
        fm, a20, gap, vr5, r20, zd60 = FMCAP[ti,ja], AMT20[ti,ja], OGAP[bi,ja], VR5[ti,ja], R20[ti,ja], ZD60[ti,ja]
        prc, div, pol = PRC30[ti,ja]>0, DIV30[ti,ja]>0, POL30[ti,ja]>0
        nms = [cd2nm.get(cds[j], "") for j in ja]
        is_ul = np.array([n in UNDERLINED_17 for n in nms], bool)
        is_ta = np.array([n in TIER_A_INST for n in nms], bool)
        is_tb = np.array([n in TIER_B_YOUZI for n in nms], bool)
        is_bad = np.array([n in TIER_D_BAD for n in nms], bool)

        liq = np.isfinite(fm)&(fm>=20)&np.isfinite(a20)&(a20>=1.0)
        if liq.sum() < topk: liq = np.isfinite(fm)&(fm>=15)&np.isfinite(a20)&(a20>=0.8)
        if liq.sum() < topk: liq = np.ones(len(ja), bool)
        m = liq & (~is_bad)
        if m.sum() < topk: m = liq

        if is_yz:
            # Archetype P3 (农林水产谷子HNB 游资脉冲型): 严禁>=+3%高开, 避R20>=+8%高位, 避星球>=15d老妖, 强加飞书强游资标志
            g_sc = np.where((gap >= 0.3) & (gap < 3.0), 0.6, np.where(gap >= 3.0, -1.2, 0.0))
            sc = (0.9 * rk(r20, asc=False) + g_sc + 0.4 * (zd60 <= 3).astype(float) - 0.8 * (zd60 >= 15).astype(float)
                  + 0.9 * is_tb.astype(float) + 0.35 * is_ul.astype(float) + 0.3 * prc.astype(float) - 0.3 * pol.astype(float))
        else:
            # Archetype P2 (食饮养殖机构白马低位波段型): 偏大票>=150亿, 强吃低位R20<=0%, 避VR5>=1.5x爆量, 严禁>=+3%高开, 强加飞书下划线/机构核心
            g_sc = np.where((gap >= 0.0) & (gap < 3.0), 0.35, np.where(gap >= 3.0, -1.2, 0.0))
            sc = (0.9 * rk(r20, asc=False) + 0.7 * (np.isfinite(vr5) & (vr5 < 1.5)).astype(float) + g_sc
                  + 0.55 * (np.isfinite(fm) & (fm >= 150)).astype(float)
                  + 0.85 * is_ul.astype(float) + 0.45 * is_ta.astype(float)
                  + 0.30 * prc.astype(float) + 0.20 * div.astype(float) - 0.35 * pol.astype(float))
        idx = np.where(m)[0]; pick = [int(ja[q]) for q in idx[np.argsort(-sc[idx])[:topk]]]
        e = ev_js(pick, bi, is_yz, use_vwap)
        if e:
            rows.append(dict(bdt=dts[bi], yr=dts[bi][:4], seg=seg, trk="P3_农游" if is_yz else "P2_食饮机构",
                             nms=",".join(cd2nm.get(cds[j],"") for j in pick),
                             d5=e[0], d20=e[1], ma=e[2], ex5=e[0]-b[0], ex20=e[1]-b[1], exma=e[2]-b[2]))
    return pd.DataFrame(rows)

print("=== [VERIFY] 大消费新消费与大众食饮 (17环节) 10因子 V1 验收 (340波段, 120bps + 5m VWAP) ===")
for tk in (1, 3):
    r = eval_v1(tk, False); rv = eval_v1(tk, True)
    r25, r26 = r[r.yr=="2025"], r[r.yr=="2026"]
    rp2, rp3 = r[r.trk=="P2_食饮机构"], r[r.trk=="P3_农游"]
    print(f"  V1 Top{tk} (n={len(r)}) | D5超={r.ex5.mean():+5.2f}% MA5出货超={r.exma.mean():+5.2f}%(VWAP:{rv.exma.mean():+5.2f}%) D20超={r.ex20.mean():+5.2f}% [25:{r25.ex20.mean():+5.2f} 26:{r26.ex20.mean():+5.2f}] | P2食饮:{rp2.ex20.mean():+5.2f}% P3农游:{rp3.ex5.mean():+5.2f}%(D5)/{rp3.ex20.mean():+5.2f}%(D20)")

r3 = eval_v1(3, False)
print("\n=== [分细池拆解] 16个多股细池 V1 Top3 逐池表现 ===")
for seg, g in r3.groupby("seg"):
    print(f"  {seg:16} [{g.trk.iloc[0]:7}] (n={len(g):2d}) | D5超={g.ex5.mean():+5.2f}% MA5超={g.exma.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | 示例:{g.nms.iloc[-1]}")

# Also quick check on Robotics 8 sub-sectors heterogeneity (which factors flip inside Robotics?)
print("\n=== [机器人 8 细池内部一致性体检] (2025-2026 90波段 · 中盘<=120亿 / 竞价前3 / 5日放量 / 10日线出货) ===")
r_rb = pd.read_csv(ROOT / "sim-portfolio/backtests_astock2/rd078_robotics_picker/rd078_robotics_v1_feishu_90waves.csv")
for seg, g in r_rb.groupby("l3"):
    print(f"  {seg:12} (n={len(g):2d}) | V1 MA5超={g.exma.mean():+5.2f}% D20超={g.exend.mean():+5.2f}% | 胜率={(g.exend>0).mean()*100:4.1f}%")
print(f"\nDONE in {time.time()-t0:.2f}s")
