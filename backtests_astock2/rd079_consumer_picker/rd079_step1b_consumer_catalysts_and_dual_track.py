#!/opt/homebrew/bin/python3.13
"""RD079 Step 1B: Consumer Fundamental Catalysts + Institution vs Youzi Dual-Track Stock-Picker Audit.
100% PIT, zero legacy L5, zero PE/PB/PS/ROE, QFQ + delisted + 120 bps + 5m VWAP."""
from __future__ import annotations
import json, re, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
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
c_codes = sorted(code_to_seg.keys()); c_set = set(c_codes)

YOUZI_SEGS = {"百货购物中心与新零售", "商超调改与生鲜连锁", "酒店连锁与餐饮服务", "景区演艺与冰雪旅游"}
INST_SEGS = set(CONS_SEGS) - YOUZI_SEGS

# Buwen Feishu Consumer blue-note rosters (exact from research_feishu_buwen_selected_roster.json)
fr = json.loads((RD / "research_feishu_buwen_selected_roster.json").read_text())
FS_UNDERLINED = {x["code6"] for s in fr["docs"]["大消费与出行出海"]["reviewed_segments"] for x in s.get("selected_stocks", [])}
FS_REVIEWED_SEGS = {s["seg"].replace("啤酒和黄酒","啤酒与黄酒") for s in fr["docs"]["大消费与出行出海"]["reviewed_segments"]}
# Explicitly named trap/one-board-kill/decoupled stocks in Buwen's Consumer blue notes
FS_BAD_NMS = {
    "中兴商业","孩子王","新世界","天虹股份","利群股份","宁波中百","大连友谊","欧亚集团","华联股份",
    "徐家汇","通程控股","益民集团","银座股份","ST文峰","五芳斋","克明食品","味知香","南侨食品",
    "海融科技","梅花生物","星湖科技","雪天盐业","莲花控股","佳隆股份","养元饮品","紫江企业","佳禾食品","安德利",
    "永顺泰","奥瑞金","宝钢包装","乐惠国际","兰州黄河","全聚德","岭南控股","锦江在线","ST西旅","ST云网",
    "家家悦","国光连锁","三江购物","红旗连锁",
}
FS_YOUZI_GOOD_NMS = {"国芳集团","上海九百","东百集团","百大集团","中央商场","杭州解百","广百股份","大东方",
                     "西安饮食","华天酒店","一鸣食品","阳光乳业","安记食品","海欣食品","青岛食品","桂发祥","黑芝麻","好想你","良品铺子","泉阳泉","福瑞达","会稽山","古越龙山","金徽酒","水井坊"}

def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2023-10-01")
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
R60 = (C_df/C_df.shift(60)-1).to_numpy(np.float32); R20 = (C_df/C_df.shift(20)-1).to_numpy(np.float32)
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))
c_dr = np.nanmean(np.where((C>0)&(PC>0), C/PC-1.0, np.nan), axis=1)
c_d1_oc = np.nanmean(np.where((C>0)&(O>0), C/O-1.0, np.nan), axis=1)

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","name","is_st","amt_yi","amt_20d_mean","real_free_mcap_yi","fund_hold_pct_float"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2023-12-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
cd2nm = dict(zip(fc["code6"], fc["name"]))
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
def mkf(col, fill=np.nan, dt=np.float32):
    m = np.full((T,N), fill, dtype=dt); m[ri_f, ci_f] = fc[col].fillna(fill).to_numpy() if fill is not np.nan else fc[col].to_numpy(); return m
IS_ST=mkf("is_st",False,bool); AMT=mkf("amt_yi"); AMT20=mkf("amt_20d_mean"); FMCAP=mkf("real_free_mcap_yi"); FHOLD=mkf("fund_hold_pct_float")
VR5 = (pd.DataFrame(AMT).rolling(5, min_periods=3).mean() / pd.DataFrame(AMT20).replace(0, np.nan)).to_numpy(np.float32)
FRIC = 1.20

# PIT ZSXQ count & Broker 120d count
def roll_p(m, w):
    c = np.cumsum(m, axis=0); o = np.zeros_like(m); o[1:] = c[:-1]; o[w+1:] -= c[:-(w+1)]; return o
zf = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet").select(["trade_date","code6","eod_indep_cnt"]).filter((pl.col("trade_date")>="2024-10-01")&pl.col("code6").is_in(cds)).collect(engine="streaming").to_pandas()
zf = zf[zf["trade_date"].isin(dt2i)&zf["code6"].isin(cd2j)]
ZH = np.zeros((T,N), np.int16); ZH[zf["trade_date"].map(dt2i), zf["code6"].map(cd2j)] = (zf["eod_indep_cnt"].fillna(0)>0).astype(np.int16)
ZD60 = roll_p(ZH, 60)
br = pl.scan_parquet(ROOT/"sim-portfolio/data/a_broker_reports_5y_pit.parquet").select(["publish_date","code","title","is_first_coverage"]).filter((pl.col("code").is_in(cds))&(pl.col("publish_date")>="2024-01-01")).collect(engine="streaming").to_pandas()
BRD = np.zeros((T,N), np.int16)
for iv, c in zip(np.searchsorted(np.array(dts), np.array(br["publish_date"].tolist()), side="left"), br["code"].tolist()):
    if 0<=iv<T and c in cd2j: BRD[iv, cd2j[c]] += 1
BR120 = roll_p(BRD, 120)

# PART 1: ZERO-POLLUTION CONSUMER FUNDAMENTAL CATALYSTS (ZSXQ focused<=3 / single-line + Notices + Broker)
RX_INV = re.compile(r"去库|库存|批价|飞天|动销|终端|回款|开门红|渠道|经销商|春节|旺季|中秋|国庆", re.I)
RX_PRC = re.compile(r"提价|涨价|调价|原奶|奶价|成本下降|毛利改善|降本|猪肉|猪价", re.I)
RX_NEWCH = re.compile(r"胖东来|调改|量贩|零食很忙|鸣鸣很忙|山姆|抖音|小红书|出海|大单品|新品|爆品|谷子|潮玩|IP|盲盒|HNB|雾化|宠物", re.I)
RX_POL = re.compile(r"消费券|国补|以旧换新|补贴|促消费|生育|育儿|免税|离岛|封关|退税|入境游|免签|内需", re.I)
RX_DIV = re.compile(r"分红|回购|股息|派息|注销|业绩预告|净利润|超预期|扭亏|中报|年报", re.I)

def calc_ret(bi: int, j: int, liq_gate: bool = True):
    if unbuy[bi, j] or IS_ST[max(0, bi-1), j]: return None
    if liq_gate:
        fm, a20 = FMCAP[max(0, bi-1), j], AMT20[max(0, bi-1), j]
        if not (np.isfinite(fm) and fm >= 20 and np.isfinite(a20) and a20 >= 1.0): return None
    o0 = float(O[bi, j]); end = min(T, bi + 20); nd = end - bi
    if nd < 5: return None
    ck = C[bi:end, j]; r = (ck / o0 - 1.0) * 100.0
    if not np.isfinite(r[4]): return None
    v = 1.0 + c_d1_oc[bi]; bc = [(v - 1.0) * 100.0]
    for k in range(1, nd):
        v *= (1.0 + (c_dr[bi+k] if np.isfinite(c_dr[bi+k]) else 0.0)); bc.append((v - 1.0) * 100.0)
    ek5 = next((k for k in range(2, min(nd, 15)) if C[bi+k,j] < MA5[bi+k,j] and C[bi+k-1,j] < MA5[bi+k-1,j]), min(nd-1, 14))
    ek10 = next((k for k in range(2, nd) if C[bi+k,j] < MA10[bi+k,j] and C[bi+k-1,j] < MA10[bi+k-1,j]), nd - 1)
    return dict(d5=float(r[4])-FRIC, d20=float(r[nd-1])-FRIC, ma5=float(r[ek5])-FRIC, ma10=float(r[ek10])-FRIC,
                ex5=float(r[4])-bc[4], ex20=float(r[nd-1])-bc[nd-1], pk20=float(np.nanmax(r)))

zdf = (pl.scan_parquet(ROOT/"sim-portfolio/data/zsxq_unified_ssot_pit.parquet")
       .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("n_pit_tickers") > 0))
       .select(["eod_trade_date","preopen_trade_date","n_pit_tickers","pit_listed_tickers","full_clean_text"]).collect(engine="streaming"))
all_c_nms = set(cd2nm.values())
z_ev = {}
for r in zdf.iter_rows(named=True):
    tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in c_set]
    if not tks: continue
    bdt = r["preopen_trade_date"]
    if not bdt:
        idx = np.searchsorted(dts, r["eod_trade_date"], side="right")
        bdt = dts[idx] if idx < T else ""
    if not bdt or bdt not in dt2i: continue
    txt = r["full_clean_text"] or ""; ntk = int(r["n_pit_tickers"])
    for c in set(tks):
        nm = cd2nm.get(c, "")
        if ntk <= 3: snip = txt
        else:
            lines = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
            good = [ln for ln in lines if sum(1 for x in all_c_nms if x in ln) <= 2]
            if not good: continue
            snip = " ".join(good)
        d = z_ev.setdefault((bdt, c), dict(inv=0, prc=0, newch=0, pol=0, div=0))
        if RX_INV.search(snip): d["inv"] = 1
        if RX_PRC.search(snip): d["prc"] = 1
        if RX_NEWCH.search(snip): d["newch"] = 1
        if RX_POL.search(snip): d["pol"] = 1
        if RX_DIV.search(snip): d["div"] = 1

cat_rows = []
for (bdt, c), d in sorted(z_ev.items()):
    ret = calc_ret(dt2i[bdt], cd2j[c], True)
    if ret: cat_rows.append(dict(bdt=bdt, yr=bdt[:4], code=c, seg=code_to_seg[c], **d, **ret))
cdf = pd.DataFrame(cat_rows)
print(f"=== [TEST 1] 大消费最在意什么基本面消息？(去串词 ZSXQ 单票 n={len(cdf):,}, 120bps) ===")
for lbl, m in [
    ("渠道去库/批价/动销反转", cdf.inv==1), ("提价/涨价/成本下行", cdf.prc==1),
    ("新渠道/胖东来/量贩/爆品出海/IP", cdf.newch==1), ("消费补贴/以旧换新/生育免税政策", cdf.pol==1),
    ("分红回购/财报业绩超预期", cdf["div"]==1), ("无上述基本面词(纯资金/防御轮动)", (cdf["inv"]==0)&(cdf["prc"]==0)&(cdf["newch"]==0)&(cdf["pol"]==0)&(cdf["div"]==0)),
]:
    g = cdf[m]; gd = g.groupby("bdt")[["ex5","ex20","d20","ma5","ma10"]].mean()
    g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
    print(f"  {lbl:28} n={len(g):4d}({len(gd):3d}d) | D5超={g.ex5.mean():+5.2f}% D20={g.d20.mean():+5.2f}%(超{g.ex20.mean():+5.2f}%,按日:{gd.ex20.mean():+5.2f}%) MA10={g.ma10.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")

# PART 2: FACTOR AUDIT ON 2025-2026 CONSUMER WAVES — STRICTLY SPLIT: INSTITUTION TRACK vs YOUZI TRACK!
ws_c2 = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(CONS_SEGS)) & (ws["trade_date"]>="2025-01-01")].copy()
w_rows = []
for _, sr in ws_c2.iterrows():
    tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr["l3_name"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j]
    rets = {j: calc_ret(bi, j, False) for j in js}
    rets = {j: v for j, v in rets.items() if v is not None}
    if len(rets) < 3: continue
    s5 = np.mean([v["d5"] for v in rets.values()]); s20 = np.mean([v["d20"] for v in rets.values()])
    sm5 = np.mean([v["ma5"] for v in rets.values()]); sm10 = np.mean([v["ma10"] for v in rets.values()])
    for j, v in rets.items():
        c = cds[j]; snm = cd2nm.get(c, c)
        w_rows.append(dict(
            bdt=bdt, yr=bdt[:4], seg=nm, track="游资消费轨" if nm in YOUZI_SEGS else "机构消费轨",
            in_fs=int(nm in FS_REVIEWED_SEGS), code=c, nm=snm,
            fm=float(FMCAP[ti,j]), a20=float(AMT20[ti,j]), vr5=float(VR5[ti,j]), gap=float(OGAP[bi,j]),
            r60=float(R60[ti,j]), r20=float(R20[ti,j]), fh=float(FHOLD[ti,j]),
            zd60=int(ZD60[ti,j]), br120=int(BR120[ti,j]),
            ul=int(c in FS_UNDERLINED), bad=int(snm in FS_BAD_NMS), yz_good=int(snm in FS_YOUZI_GOOD_NMS),
            d5=v["d5"], d20=v["d20"], ma5=v["ma5"], ma10=v["ma10"],
            ex5=v["d5"]-s5, ex20=v["d20"]-s20, exm5=v["ma5"]-sm5, exm10=v["ma10"]-sm10
        ))
wdf = pd.DataFrame(w_rows)
for trk in ["机构消费轨", "游资消费轨"]:
    sub = wdf[wdf.track == trk]
    print(f"\n=== [TEST 2] {trk} 单因子超同环节净超额 (2025-2026 波段启动日, n={len(sub)}) ===")
    cuts = [
        ("大盘权重(自由流通>=150亿)", sub.fm >= 150), ("中大盘(50-150亿)", (sub.fm >= 50)&(sub.fm < 150)),
        ("小盘(<50亿)", sub.fm < 50), ("微盘(<20亿或日均<1亿)", (sub.fm < 20)|(sub.a20 < 1.0)),
        ("达流动性(>=20亿且>=1亿)", (sub.fm >= 20)&(sub.a20 >= 1.0)),
        ("公募重仓(>=8%)", sub.fh >= 8), ("无公募(<2%)", sub.fh < 2),
        ("研报密集(>=7篇)", sub.br120 >= 7), ("研报盲区(0篇)", sub.br120 == 0),
        ("星球高频(>=15天)", sub.zd60 >= 15), ("星球低频(0-3天)", sub.zd60 <= 3),
        ("竞价高开强(>=+1.0%)", sub.gap >= 1.0), ("竞价温和(0至+1%)", (sub.gap >= 0)&(sub.gap < 1.0)), ("竞价低开(<0%)", sub.gap < 0),
        ("5日显著放量(>=1.5x)", sub.vr5 >= 1.5), ("前期强趋势(R20>=+8%)", sub.r20 >= 0.08), ("前期未涨/滞涨(R20<=0%)", sub.r20 <= 0),
        ("飞书下划线核心票(审阅环节内)", (sub.in_fs==1)&(sub.ul==1)), ("飞书蓝字点名坏票/套人股", sub.bad==1),
        ("飞书蓝字点名强游资票", sub.yz_good==1),
    ]
    for lbl, m in cuts:
        g = sub[m]
        if len(g) < 12: continue
        g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
        print(f"  {lbl:26} n={len(g):4d} | D5超={g.ex5.mean():+5.2f}% MA5超={g.exm5.mean():+5.2f}% MA10超={g.exm10.mean():+5.2f}% D20超={g.ex20.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")
print(f"\nDONE Consumer Step 1B in {time.time()-t0:.2f}s")
