#!/opt/homebrew/bin/python3.13
"""RD079 Consumer V1 Verified: Dual-Track Consumer Stock Picker (Institution Track vs Youzi Track).
100% from scratch, zero legacy L5, zero PE/PB/PS/ROE, QFQ + delisted + 120 bps + 5m VWAP + 2026 concrete audit."""
from __future__ import annotations
import json, re, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd079_consumer_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
cons_l3_canon = set(ws[ws["group"] == "消费"]["l3_name"].unique().tolist())
seg_to_codes, code_to_seg = {}, {}
for l1, segs in raw["l1_segments"].items():
    for s in segs:
        if s["seg"] in cons_l3_canon and len(s["codes"]) >= 3:
            cs = [str(c)[:6] for c in s["codes"]]
            seg_to_codes[s["seg"]] = cs
            for c in cs: code_to_seg[c] = s["seg"]
CONS_SEGS = sorted(seg_to_codes.keys())
c_codes = sorted(code_to_seg.keys())
YOUZI_SEGS = {"百货购物中心与新零售", "商超调改与生鲜连锁", "酒店连锁与餐饮服务", "景区演艺与冰雪旅游"}

fr = json.loads((RD / "research_feishu_buwen_selected_roster.json").read_text())
FS_UNDERLINED = {x["code6"] for s in fr["docs"]["大消费与出行出海"]["reviewed_segments"] for x in s.get("selected_stocks", [])}
FS_BAD_NMS = {
    "中兴商业","孩子王","新世界","天虹股份","利群股份","宁波中百","大连友谊","欧亚集团","华联股份",
    "徐家汇","通程控股","益民集团","银座股份","ST文峰","五芳斋","克明食品","味知香","南侨食品",
    "海融科技","梅花生物","星湖科技","雪天盐业","莲花控股","佳隆股份","养元饮品","紫江企业","佳禾食品","安德利",
    "永顺泰","奥瑞金","宝钢包装","乐惠国际","兰州黄河","全聚德","岭南控股","锦江在线","ST西旅","ST云网",
    "家家悦","国光连锁","三江购物","红旗连锁",
}

def load_px(p: Path) -> pl.DataFrame:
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
C_df = pd.DataFrame(C); PC = C_df.shift(1).to_numpy(np.float32)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(np.float32)
R20 = (C_df/C_df.shift(20)-1).to_numpy(np.float32); R60 = (C_df/C_df.shift(60)-1).to_numpy(np.float32)
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","name","is_st","amt_yi","amt_20d_mean","real_free_mcap_yi","fund_hold_pct_float"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2024-09-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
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

# 5m 09:35 VWAP slippage bars
wh = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
b_list = [pl.scan_parquet(wh/f"{c}.parquet").filter(pl.col("hhmm_int")==935).select(["c6","date","open","high","low","close","volume","amount"]).collect() for c in cds if (wh/f"{c}.parquet").exists()]
b935 = pl.concat(b_list, how="vertical").unique(subset=["c6","date"], keep="first").to_pandas() if b_list else pd.DataFrame()
b935_map = {(r.c6, r.date): r for r in b935.itertuples(index=False)} if len(b935) else {}
FRIC = 1.20

# Also load clean 45d PIT Consumer catalyst flags (price-hike/cost-down, dividend/earnings, policy-trap)
RX_PRC = re.compile(r"提价|涨价|调价|原奶|奶价|成本下降|毛利改善|降本|猪肉|猪价", re.I)
RX_DIV = re.compile(r"分红|回购|股息|派息|注销|业绩预告|净利润|超预期|扭亏", re.I)
RX_POL = re.compile(r"消费券|国补|以旧换新|补贴|促消费|生育|育儿|免税|离岛|封关", re.I)
zdf = (pl.scan_parquet(ROOT/"sim-portfolio/data/zsxq_unified_ssot_pit.parquet")
       .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("n_pit_tickers") > 0))
       .select(["eod_trade_date","n_pit_tickers","pit_listed_tickers","full_clean_text"]).collect(engine="streaming"))
c_set = set(cds); all_cnms = set(cd2nm.values())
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
            good = [ln for ln in lns if sum(1 for x in all_cnms if x in ln) <= 2]
            if not good: continue
            snip = " ".join(good)
        j = cd2j[c]
        if RX_PRC.search(snip): C_PRC[ti, j] = 1
        if RX_DIV.search(snip): C_DIV[ti, j] = 1
        if RX_POL.search(snip): C_POL[ti, j] = 1
PRC30 = rp(C_PRC, 30); DIV30 = rp(C_DIV, 30); POL30 = rp(C_POL, 30)

def rk(x, asc=True): return pd.Series(x).rank(ascending=asc, pct=True).fillna(0.5).to_numpy(dtype=np.float64)

def ev_js(jlist, bi, is_yz: bool, use_vwap: bool = False):
    o0 = O[bi, jlist].copy(); bdt = dts[bi]; hit = 0
    if use_vwap:
        for ki, j in enumerate(jlist):
            bar = b935_map.get((cds[j], bdt))
            if bar is not None and bar.open > 0:
                vw = (bar.amount/bar.volume) if (bar.volume>0 and bar.amount>0) else (bar.open+bar.high+bar.low+bar.close)/4.0
                if not (0.75*bar.open <= vw <= 1.25*bar.open): vw = (bar.open+bar.high+bar.low+bar.close)/4.0
                o0[ki] = o0[ki] * (vw / bar.open); hit += 1
    end = min(T, bi+20); nd = end-bi; ck = C[bi:end, jlist]
    rm = np.where((ck>0)&np.isfinite(ck), (ck/o0[None,:]-1)*100.0, np.nan)
    cv = np.nanmean(rm, axis=1)
    if not np.isfinite(cv).any(): return None
    d5 = float(cv[min(4, nd-1)]) - FRIC; d20 = float(cv[nd-1]) - FRIC
    nd15 = min(T, bi+15)-bi; ex = []
    for ci_k, j in enumerate(jlist):
        if is_yz:
            # Youzi Consumer track exit: 1-day break below MA5!
            ek = next((k for k in range(1, nd15) if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and C[bi+k,j]<MA5[bi+k,j]), nd15-1)
        else:
            # Institution Consumer track exit: 2-day consec break below MA5!
            ek = next((k for k in range(2, nd15) if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]), nd15-1)
        if np.isfinite(rm[ek, ci_k]): ex.append(float(rm[ek, ci_k]) - FRIC)
    return (float(np.nanmax(cv)), d5, d20, float(np.mean(ex)), hit) if ex else None

ws_c2 = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(CONS_SEGS)) & (ws["trade_date"]>="2025-01-01")].copy()

def run_mode(mode: str, topk: int = 3, use_vwap: bool = False):
    rows = []
    for sr in ws_c2.itertuples(index=False):
        tdt, bdt, nm = sr.trade_date, sr.buy_date, sr.l3_name
        if tdt not in dt2i or bdt not in dt2i: continue
        ti, bi = dt2i[tdt], dt2i[bdt]; is_yz = nm in YOUZI_SEGS
        js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
        if len(js) < 3: continue
        b = ev_js(js, bi, is_yz, False)
        if b is None: continue
        ja = np.array(js, np.int32)
        fm, a20, gap, vr5, r20, r60, zd60 = FMCAP[ti,ja], AMT20[ti,ja], OGAP[bi,ja], VR5[ti,ja], R20[ti,ja], R60[ti,ja], ZD60[ti,ja]
        prc, div, pol = PRC30[ti,ja]>0, DIV30[ti,ja]>0, POL30[ti,ja]>0
        is_ul = np.array([cds[j] in FS_UNDERLINED for j in ja], bool)
        is_bad = np.array([cd2nm.get(cds[j],"") in FS_BAD_NMS for j in ja], bool)

        liq = np.isfinite(fm)&(fm>=20)&np.isfinite(a20)&(a20>=1.0)
        if liq.sum() < topk: liq = np.isfinite(fm)&(fm>=15)&np.isfinite(a20)&(a20>=0.8)
        if liq.sum() < topk: liq = np.ones(len(ja), bool)

        if mode == "00_原赛道等权":
            pick = js
        else:
            # 10-Factor Consumer V1 (Dual-Track: Institution vs Youzi!)
            if is_yz:
                # Youzi Consumer: low R20 (not chasing +8%), NOT volume climax (VR5<1.5), mild green open (0..+1.5%), low ZSXQ newcomer (<=3d), avoid >=15d old yao
                gap_ok = np.where((gap >= 0.0) & (gap <= 1.5), 0.7, np.where(gap > 2.5, -0.7, np.where(gap < -1.5, -0.2, 0.1)))
                sc = (1.0 * rk(r20, asc=False)  # lower R20 = higher score!
                      + 0.7 * (np.isfinite(vr5) & (vr5 < 1.5)).astype(float)
                      + gap_ok
                      + 0.6 * (zd60 <= 3).astype(float) - 0.7 * (zd60 >= 15).astype(float)
                      + 0.3 * prc.astype(float) - 0.3 * pol.astype(float))
            else:
                # Institution Consumer: low R20 (<=0% or lower rank), NOT volume climax (VR5<1.5), mild-to-solid open (0..+4%, cap >=+5%), Feishu underlined core (+0.55), price-hike/dividend (+0.3), policy trap (-0.3)
                gap_ok = np.where((gap >= 0.0) & (gap < 4.5), 0.55, np.where(gap >= 5.0, -0.9, 0.0))
                sc = (1.0 * rk(r20, asc=False)
                      + 0.6 * (np.isfinite(vr5) & (vr5 < 1.5)).astype(float)
                      + gap_ok
                      + 0.3 * (zd60 <= 5).astype(float)
                      + 0.35 * prc.astype(float) + 0.20 * div.astype(float) - 0.35 * pol.astype(float))
                if "叠飞书" in mode:
                    sc = sc + 0.55 * is_ul.astype(float)
            m = liq & (~is_bad) if "叠飞书" in mode else liq
            if m.sum() < topk: m = liq
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc[idx])[:topk]]]

        e = ev_js(pick, bi, is_yz, use_vwap)
        if e:
            rows.append(dict(bdt=bdt, yr=bdt[:4], seg=nm, trk="游资轨" if is_yz else "机构轨",
                             nms=",".join(cd2nm.get(cds[j],"") for j in pick),
                             d5=e[1], d20=e[2], ma=e[3], b_d5=b[1], b_d20=b[2], b_ma=b[3],
                             ex5=e[1]-b[1], ex20=e[2]-b[2], exma=e[3]-b[3]))
    return pd.DataFrame(rows)

print("=== RD079 大消费双轨 10因子 V1 终审验证 (2025-2026 OOS 129波段, 120 bps + 5m VWAP) ===")
for m, tk in [("00_原赛道等权",1), ("V1_纯PIT双轨",1), ("V1_纯PIT双轨",3), ("V1_叠飞书剔坏+下划线",1), ("V1_叠飞书剔坏+下划线",3)]:
    r = run_mode(m, tk, False); rv = run_mode(m, tk, True)
    r25, r26 = r[r.yr=="2025"], r[r.yr=="2026"]
    ri, ry = r[r.trk=="机构轨"], r[r.trk=="游资轨"]
    print(f"  {m:22} Top{tk} (n={len(r)}) | D5超={r.ex5.mean():+5.2f}% MA5出货超={r.exma.mean():+5.2f}%(VWAP:{rv.exma.mean():+5.2f}%) D20超={r.ex20.mean():+5.2f}% [25:{r25.ex20.mean():+5.2f} 26:{r26.ex20.mean():+5.2f}] | 机:{ri.ex20.mean():+5.2f}% 游:{ry.ex20.mean():+5.2f}%")

r_best = run_mode("V1_叠飞书剔坏+下划线", 3, False)
print("\n=== 2026 下半年大消费逐笔实盘抽查 (Top3) ===")
for r in r_best[r_best.bdt >= "2026-07-01"].tail(12).itertuples(index=False):
    print(f"  {r.bdt} [{r.trk}·{r.seg:12}] Top3={r.nms:20} | MA5出货={r.ma:+5.1f}%(赛道{r.b_ma:+5.1f}%) D20={r.d20:+5.1f}%(赛道{r.b_d20:+5.1f}%)")
print(f"\nDONE RD079 V1 in {time.time()-t0:.2f}s")
