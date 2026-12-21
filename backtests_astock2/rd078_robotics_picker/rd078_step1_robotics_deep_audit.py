#!/opt/homebrew/bin/python3.13
"""RD078 Step 1: Brand-new, zero-legacy, Robotics-only (高端制造 8 L3 segments) stock-picker study.
Zero PE/PB/PS/ROE, zero L5 legacy code, strict QFQ + delisted + 120 bps + 2021-2024 Train vs 2025-2026 OOS + 5m slippage."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd078_robotics_picker"
OUT.mkdir(parents=True, exist_ok=True)
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

# 1. Exact 8 Robotics L3 segments inside 高端制造 (strictly from l3_core_pools_latest.json)
raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {}
for l1, segs in raw_p["l1_segments"].items():
    if "机器人" in l1:
        for s in segs:
            seg_to_codes[s["seg"]] = [str(c)[:6] for c in s["codes"]]
ROBOT_SEGS = sorted(seg_to_codes.keys())
rb_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
print(f"Robotics 8 L3s: {len(ROBOT_SEGS)} segs, {len(rb_codes)} unique pool stocks")

# Stock names + Buwen's Feishu robotics annotations (strictly separate from pure PIT backtest!)
nm_df = pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["code6", "name"]).unique(subset=["code6"], keep="last").collect(engine="streaming")
cd2nm = dict(zip(nm_df["code6"].to_list(), nm_df["name"].to_list()))
nm2cd = {nm: c for c, nm in cd2nm.items()}
def res_nms(nms):
    s = set()
    for n in nms:
        if n in nm2cd: s.add(nm2cd[n]); continue
        hits = [c for nm, c in nm2cd.items() if nm.startswith(n) and not nm.startswith(("ST", "*ST"))]
        if hits: s.add(hits[0])
    return s

FEISHU_BAD_ROBO = res_nms([
    # 正文明确负评：蹭概念/难涨/无弹性 + 正文明确称半年前已钝化老龙
    "襄阳轴承", "均胜电子", "信质集团", "儒竞科技", "科力尔", "祥明智能", "方正电机", "中研股份", "新瀚新材",
    "拓普集团", "三花智控", "绿的谐波", "中大力德", "汇川技术", "柯力传感", "蓝思科技", "银轮股份", "杭叉集团", "北自科技",
])
FEISHU_CORE_ROBO = res_nms([
    "五洲新春", "浙江荣泰", "北特科技", "新泉股份", "铁流股份", "双环传动", "精锻科技", "光洋股份", "雷迪克",
    "兆威机电", "征和工业", "维宏股份", "鸣志电器", "峰岹科技", "雷赛智能", "田中精机",
    "福莱新材", "鹿山新材", "安培龙", "奥比中光", "敏芯股份", "凡拓数创", "兆丰股份", "德马科技", "广和通",
    "杭州柯林", "上纬新材", "杰克科技", "拓斯达",
])

# 2. Load 6Y QFQ prices (incl. delisted) for Robotics pool
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p).select(["ticker", "date", "open", "high", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2020-07-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(rb_codes))
        .with_columns([(pl.col("open") / pl.col("qfq")).alias("ao"), (pl.col("close") / pl.col("qfq")).alias("ac")])
        .select(["dt", "code", "open", "ao", "ac"]).collect(engine="streaming")
    )
ad = pl.concat([load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_daily.parquet"), load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")], how="vertical").unique(subset=["dt","code"], keep="first")
dts = sorted(ad["dt"].unique().to_list()); dt2i = {d:i for i,d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c:j for j,c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T,N), np.nan, np.float32); C = np.full((T,N), np.nan, np.float32); RO = np.full((T,N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32); ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri,ci] = ad["ao"].to_numpy(); C[ri,ci] = ad["ac"].to_numpy(); RO[ri,ci] = ad["open"].to_numpy()
del ad

C_df = pd.DataFrame(C)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
PC = C_df.shift(1).to_numpy(dtype=np.float32)
R20 = (C_df / C_df.shift(20) - 1.0).to_numpy(dtype=np.float32)
R60 = (C_df / C_df.shift(60) - 1.0).to_numpy(dtype=np.float32)
R120 = (C_df / C_df.shift(120) - 1.0).to_numpy(dtype=np.float32)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
IS_20 = np.array([c.startswith(("30","68")) for c in cds], dtype=bool)

# 3. Load strictly PIT features for Robotics stocks ONLY (zero valuation cols!)
fc = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
    .select(["date", "code6", "is_st", "ret", "amt_yi", "amt_20d_mean", "turn_pct", "real_free_mcap_yi", "fund_hold_pct_float", "fund_cnt_strict_pit", "fund_cnt_qoq", "zt_cnt_20d", "zt_cnt_60d"])
    .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2020-12-01") & pl.col("code6").is_in(cds))
    .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
    .collect(engine="streaming").to_pandas()
)
fc = fc[fc["dt"].isin(dt2i) & fc["code6"].isin(cd2j)]
ri_f = fc["dt"].map(dt2i).to_numpy(np.int32); ci_f = fc["code6"].map(cd2j).to_numpy(np.int32)
def mkf(col, fill=np.nan, dt=np.float32):
    m = np.full((T, N), fill, dtype=dt)
    m[ri_f, ci_f] = fc[col].fillna(fill).to_numpy() if fill is not np.nan else fc[col].to_numpy()
    return m
IS_ST = mkf("is_st", False, bool); RET = mkf("ret"); AMT = mkf("amt_yi"); AMT20 = mkf("amt_20d_mean")
FMCAP = mkf("real_free_mcap_yi"); FHOLD = mkf("fund_hold_pct_float"); FCNT = mkf("fund_cnt_strict_pit"); FQOQ = mkf("fund_cnt_qoq")
ZT20 = mkf("zt_cnt_20d", 0.0); ZT60 = mkf("zt_cnt_60d", 0.0)
VR5 = (pd.DataFrame(AMT).rolling(5, min_periods=3).mean() / pd.DataFrame(AMT20).replace(0, np.nan)).to_numpy(dtype=np.float32)
del fc

# ZSXQ 60d mention days (2024-10..2026-12), Broker 120d count (6Y), Events (6Y)
def rp(m, w):
    cs = np.cumsum(m, axis=0); o = np.zeros_like(m); o[1:] = cs[:-1]; o[w+1:] -= cs[:-(w+1)]; return o

zf = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet").select(["trade_date","code6","eod_indep_cnt"]).filter((pl.col("trade_date")>="2024-10-01")&pl.col("code6").is_in(cds)).collect(engine="streaming").to_pandas()
zf = zf[zf["trade_date"].isin(dt2i)&zf["code6"].isin(cd2j)]
ZH = np.zeros((T,N), np.int16); ZH[zf["trade_date"].map(dt2i), zf["code6"].map(cd2j)] = (zf["eod_indep_cnt"].fillna(0)>0).astype(np.int16)
ZD60 = rp(ZH, 60)

br = pl.scan_parquet(ROOT/"sim-portfolio/data/a_broker_reports_5y_pit.parquet").select(["publish_date","code"]).filter(pl.col("code").is_in(cds)).collect(engine="streaming")
BRD = np.zeros((T,N), np.int16)
for iv, cs in zip(np.searchsorted(np.array(dts), np.array(br["publish_date"].to_list()), side="left"), br["code"].to_list()):
    if 0<=iv<T and cs in cd2j: BRD[iv, cd2j[cs]] += 1
BR120 = rp(BRD, 120)

ev = pl.concat([pl.read_parquet(RD/"research_event_archetypes_5y_pit.parquet", columns=["trade_date","code6","sub_type"]), pl.read_parquet(RD/"research_r1_addons_5y_pit.parquet", columns=["trade_date","code6","sub_type"])], how="vertical").with_columns(pl.col("trade_date").cast(pl.String).str.slice(0,10).alias("dt")).filter(pl.col("code6").is_in(cds)&pl.col("dt").is_in(dts))
def b_ev(subs, w):
    m = np.zeros((T,N), np.int16)
    s = ev.filter(pl.col("sub_type").is_in(list(subs)))
    for d_s, c_s in zip(s["dt"].to_list(), s["code6"].to_list()): m[dt2i[d_s], cd2j[c_s]] += 1
    cs = np.cumsum(m, axis=0); o = cs.copy(); o[w:] -= cs[:-w]; return (o > 0).astype(np.int8)
EV_IR = b_ev({"E4b_CONTRACT_IR_QA"}, 60)
EV_INF = b_ev({"E1c_STMT_DECL_INFLECT", "E1a_PREANN_TURN", "E1d_PREANN_DEDUCT_TURN", "E1d_STMT_DEDUCT_TURN"}, 60)
EV_MA30 = b_ev({"E3a_CONTROL_CHANGE", "E3b_MA_ACQ", "E4a_CONTRACT_NOTICE"}, 30)

# Youzi 2Y ZT memory (strictly backward asof <= trade_date)
ym = pl.read_parquet(ROOT/"sim-portfolio/data/mainline_master/stock_youzi_catalyst_memory_5y_pit.parquet", columns=["trade_date","code6","zt_cnt_2y","is_multi_theme_switcher"]).filter(pl.col("code6").is_in(cds)).with_columns(pl.col("trade_date").str.strptime(pl.Date,"%Y-%m-%d").alias("ed")).unique(subset=["code6","ed"], keep="last").sort(["code6","ed"])
dt_np = np.array([np.datetime64(d, "D") for d in dts])
ZT2Y = np.zeros((T,N), np.int16); MULTI = np.zeros((T,N), np.int8)
for c6, g in ym.group_by("code6"):
    cs = c6[0] if isinstance(c6, tuple) else c6
    if cs not in cd2j: continue
    j = cd2j[cs]; ed = g["ed"].to_numpy().astype("datetime64[D]")
    pos = np.searchsorted(ed, dt_np, side="right") - 1; v = pos >= 0
    if not v.any(): continue
    age = (dt_np[v] - ed[pos[v]]).astype(np.int64); fr = age <= 730
    it = np.where(v)[0][fr]; pf = pos[v][fr]
    ZT2Y[it, j] = g["zt_cnt_2y"].to_numpy()[pf]; MULTI[it, j] = g["is_multi_theme_switcher"].to_numpy()[pf].astype(np.int8)
del zf, br, ev, ym

# Load 5m 09:35 bars for all Robotics codes (for real-world slippage audit!)
wh = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
b_list = []
for c in cds:
    fp = wh / f"{c}.parquet"
    if fp.exists():
        b_list.append(pl.scan_parquet(fp).filter(pl.col("hhmm_int") == 935).select(["c6","date","open","high","low","close","volume","amount"]).collect())
f_all = pl.scan_parquet(ROOT/"sim-portfolio/data/all_strategies_5m_complete_pit.parquet").filter((pl.col("hhmm_int")==935)&pl.col("c6").is_in(cds)).select(["c6","date","open","high","low","close","volume","amount"]).with_columns([pl.col(x).cast(pl.Float32) for x in ["open","high","low","close"]]+[pl.col(x).cast(pl.Float64) for x in ["volume","amount"]]).collect(engine="streaming")
if len(f_all): b_list.append(f_all)
b935 = pl.concat(b_list, how="vertical").unique(subset=["c6","date"], keep="first").to_pandas() if b_list else pd.DataFrame()
b935_map = {(r.c6, r.date): r for r in b935.itertuples(index=False)} if len(b935) else {}
print(f"Loaded Robotics PIT stack + {len(b935)} 09:35 5m bars in {time.time()-t0:.2f}s")

FRIC = 1.20
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
ws_r = ws[(ws["is_wave_start"] == True) & (ws["l3_name"].isin(ROBOT_SEGS))].copy()
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1_r = ssot[(ssot["c1_buy"] == True) & (ssot["l3_name_1"].isin(ROBOT_SEGS))].copy()

def stock_eval(jlist: list[int], bi: int, h: int = 20, use_vwap: bool = False):
    if not jlist: return None
    o0 = O[bi, jlist].copy()
    bdt = dts[bi]
    vwap_matched = 0
    if use_vwap:
        for k_i, j in enumerate(jlist):
            bar = b935_map.get((cds[j], bdt))
            if bar is not None and bar.open > 0:
                vw = (bar.amount / bar.volume) if (bar.volume > 0 and bar.amount > 0) else (bar.open + bar.high + bar.low + bar.close) / 4.0
                if not (0.75 * bar.open <= vw <= 1.25 * bar.open): vw = (bar.open + bar.high + bar.low + bar.close) / 4.0
                o0[k_i] = o0[k_i] * (vw / bar.open)
                vwap_matched += 1
    end = min(T, bi + h); nd = end - bi; ck = C[bi:end, jlist]
    rm = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    cv = np.nanmean(rm, axis=1)
    if not np.isfinite(cv).any(): return None
    d5 = float(cv[min(4, nd - 1)]) - FRIC; dend = float(cv[nd - 1]) - FRIC
    nd15 = min(T, bi + 15) - bi; ex = []
    for ci_k, j in enumerate(jlist):
        ek = nd15 - 1
        for k in range(2, nd15):
            if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and np.isfinite(C[bi+k-1,j]) and np.isfinite(MA5[bi+k-1,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]:
                ek = k; break
        if np.isfinite(rm[ek, ci_k]): ex.append(float(rm[ek, ci_k]) - FRIC)
    return (float(np.nanmax(cv)), d5, dend, float(np.mean(ex)), vwap_matched) if ex else None

# A. Robotics Auction-Gap Bucket Check (2021-2026, n=177 waves, liquidity floor >=15yi & >=1yi)
a_rows = []
for _, sr in ws_r.iterrows():
    tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr["l3_name"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    ja = np.array(js, dtype=np.int32); o0 = O[bi, ja]; end20 = min(T, bi+20); nd20 = end20-bi; ck = C[bi:end20, ja]
    rm = np.where((ck>0)&np.isfinite(ck), (ck/o0[None,:]-1)*100, np.nan)
    d5 = rm[min(4,nd20-1),:]-FRIC; d20 = rm[nd20-1,:]-FRIC
    nd15 = min(T, bi+15)-bi; ma5 = np.full(len(ja), np.nan, np.float32)
    for ci_k, j in enumerate(ja):
        ek = nd15-1
        for k in range(2, nd15):
            if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and np.isfinite(C[bi+k-1,j]) and np.isfinite(MA5[bi+k-1,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]:
                ek = k; break
        if np.isfinite(rm[ek, ci_k]): ma5[ci_k] = float(rm[ek, ci_k]) - FRIC
    b5, b20, bma = float(np.nanmean(d5)), float(np.nanmean(d20)), float(np.nanmean(ma5))
    a_rows.append(pd.DataFrame(dict(sp="TR" if tdt<="2024-12-31" else "OOS", gap=OGAP[bi,ja], fm=FMCAP[ti,ja], amt=AMT20[ti,ja],
                                    fhold=FHOLD[ti,ja], r60=R60[ti,ja], r120=R120[ti,ja], vr5=VR5[ti,ja], is20=IS_20[ja],
                                    zd60=ZD60[ti,ja], br120=BR120[ti,ja], zt2y=ZT2Y[ti,ja], multi=MULTI[ti,ja],
                                    ev_ir=EV_IR[ti,ja], ev_inf=EV_INF[ti,ja], ev_ma30=EV_MA30[ti,ja],
                                    ex5=d5-b5, ex20=d20-b20, exma=ma5-bma)))
adf = pd.concat(a_rows, ignore_index=True)
adf_l = adf[(adf.fm >= 15) & (adf.amt >= 1.0)]

print("=== 1. 机器人8环节: 09:25竞价幅度分层 (卡流通>=15亿 & 日均>=1亿, 120 bps) ===")
for lo, hi, lbl in [(-99, 0, "<0%(低开)"), (0, 2, "0至2%(温和)"), (2, 5, "2至5%(强势)"), (5, 8, "5至8%(抢筹)"), (8, 99, ">=8%(高开追)")]:
    sub = adf_l[(adf_l.gap >= lo) & (adf_l.gap < hi)]
    tr, oo = sub[sub.sp=="TR"], sub[sub.sp=="OOS"]
    print(f"  {lbl:12} | TR(n={len(tr):3d}): MA5={tr.exma.mean():+5.2f}% D20={tr.ex20.mean():+5.2f}% | OOS(n={len(oo):3d}): MA5={oo.exma.mean():+5.2f}% D5={oo.ex5.mean():+5.2f}% D20={oo.ex20.mean():+5.2f}%")

print("\n=== 2. 机器人8环节: 单因子逐一剥离 (TRAIN 21-24 vs STRICT OOS 25-26, 120 bps) ===")
tests = [
    ("流动性(>=20亿 & >=1亿)", (adf.fm>=20)&(adf.amt>=1.0)),
    ("中小盘(20至120亿 & >=1亿)", (adf.fm>=20)&(adf.fm<=120)&(adf.amt>=1.0)),
    ("公募重仓抱团(>=10%)", adf.fhold>=10),
    ("半年已涨透(ret_120d>50%)", adf.r120>0.50),
    ("近60日涨透(ret_60d>30%)", adf.r60>0.30),
    ("研报扎堆(6月>=7篇)", adf.br120>=7),
    ("研报盲区(6月0篇)", adf.br120==0),
    ("近2年零涨停新面孔", adf.zt2y==0),
    ("多题材游资壳", adf.multi==1),
    ("近5日放量(vr5>=1.4)", adf.vr5>=1.4),
    ("20cm板块", adf.is20==True),
    ("10cm主板", adf.is20==False),
    ("互动易定点(60d)", adf.ev_ir==1),
    ("扣非拐点(60d)", adf.ev_inf==1),
    ("正式大合同或并购(30d)", adf.ev_ma30==1),
]
for lbl, m in tests:
    tr, oo = adf[m & (adf.sp=="TR")], adf[m & (adf.sp=="OOS")]
    if len(tr) >= 10 and len(oo) >= 10:
        print(f"  {lbl:24} | TR(n={len(tr):4d}): MA5={tr.exma.mean():+5.2f}% D20={tr.ex20.mean():+5.2f}% | OOS(n={len(oo):4d}): MA5={oo.exma.mean():+5.2f}% D5={oo.ex5.mean():+5.2f}% D20={oo.ex20.mean():+5.2f}%")

# B. Clean Low-DOF Robotics Prototypes (Pure PIT vs Feishu-cleaned, Top1 & Top2, plus 5m VWAP check!)
def rk(x, asc=True): return pd.Series(x).rank(ascending=asc, pct=True).fillna(0.5).to_numpy(dtype=np.float64)

def run_rb_proto(df_ev, l3_col, h=20, proto="RB_PIT_V1", topk=1, use_vwap=False):
    rows = []
    for _, sr in df_ev.iterrows():
        tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr[l3_col]
        if tdt not in dt2i or bdt not in dt2i: continue
        ti, bi = dt2i[tdt], dt2i[bdt]
        js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
        if not js: continue
        b = stock_eval(js, bi, h, False)
        if b is None: continue
        ja = np.array(js, dtype=np.int32)
        fm = FMCAP[ti, ja]; a20 = AMT20[ti, ja]; gap = OGAP[bi, ja]; vr5 = VR5[ti, ja]
        fh = FHOLD[ti, ja]; r60 = R60[ti, ja]; r120 = R120[ti, ja]; zd60 = ZD60[ti, ja]; br120 = BR120[ti, ja]
        is_bad_fs = np.array([cds[j] in FEISHU_BAD_ROBO for j in ja], bool)
        is_core_fs = np.array([cds[j] in FEISHU_CORE_ROBO for j in ja], bool)

        # Hard Gate 1: Liquidity floor (>=20yi & >=1yi; fallback >=15yi & >=0.8yi -> all)
        liq = np.isfinite(fm) & (fm >= 20) & np.isfinite(a20) & (a20 >= 1.0)
        if liq.sum() < 2: liq = np.isfinite(fm) & (fm >= 15) & np.isfinite(a20) & (a20 >= 0.8)
        if not liq.any(): liq = np.ones(len(ja), bool)

        # Hard Gate 2: Capital + Old-Story Dragon Exclusion (NO arbitrary 300yi cap cut! Pure capital/story fatigue!)
        # Tired Old Dragon = (fund_hold>=10%) OR (6m gain>50%) OR (6m broker>=7) OR (past 60d ZSXQ>=20d when available)
        tired_pit = (np.isfinite(fh) & (fh >= 10)) | (np.isfinite(r120) & (r120 > 0.50)) | (br120 >= 7) | (zd60 >= 20)
        # Auction cap <= 6.5% to avoid extreme +7.6% open-chase dump (like 宁波东力)
        no_chase = np.isfinite(gap) & (gap <= 6.5)

        if proto == "00_原赛道等权":
            pick = js
        elif proto == "RB_P1_仅流动性+剔资金老龙+竞价TopK(纯PIT)":
            m = liq & (~tired_pit)
            if not m.any(): m = liq
            idx = np.where(m & np.isfinite(gap))[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-gap[idx])[:topk]]] if len(idx) else js[:topk]
        elif proto == "RB_P2_纯PIT_流动性+剔老龙+竞价(<=6.5%)+放量双秩":
            m = liq & (~tired_pit) & no_chase
            if not m.any(): m = liq & (~tired_pit)
            if not m.any(): m = liq
            sc = 1.0 * rk(gap, True) + 0.8 * rk(vr5, True) + 0.4 * (br120 == 0).astype(float) + 0.4 * (ZT2Y[ti, ja] == 0).astype(float) - 0.5 * (EV_MA30[ti, ja] > 0).astype(float)
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc[idx])[:topk]]]
        elif proto == "RB_P3_纯PIT_仅剔老龙+中盘(<=120亿)+放量竞价":
            m = liq & (~tired_pit) & (fm <= 120) & no_chase
            if not m.any(): m = liq & (~tired_pit)
            if not m.any(): m = liq
            sc = 1.0 * rk(gap, True) + 0.8 * rk(vr5, True) + 0.3 * (br120 == 0).astype(float)
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc[idx])[:topk]]]
        elif proto == "RB_F1_P2叠飞书蓝字剔坏票(蹭概念与钝化老龙)":
            m = liq & (~tired_pit) & (~is_bad_fs) & no_chase
            if not m.any(): m = liq & (~is_bad_fs)
            if not m.any(): m = liq
            sc = 1.0 * rk(gap, True) + 0.8 * rk(vr5, True) + 0.4 * (br120 == 0).astype(float) + 0.4 * (ZT2Y[ti, ja] == 0).astype(float) - 0.5 * (EV_MA30[ti, ja] > 0).astype(float)
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc[idx])[:topk]]]
        elif proto == "RB_F2_P2叠飞书剔坏票+下划线核心轻加分":
            m = liq & (~tired_pit) & (~is_bad_fs) & no_chase
            if not m.any(): m = liq & (~is_bad_fs)
            if not m.any(): m = liq
            sc = 1.0 * rk(gap, True) + 0.8 * rk(vr5, True) + 0.4 * is_core_fs.astype(float) + 0.3 * (br120 == 0).astype(float) - 0.5 * (EV_MA30[ti, ja] > 0).astype(float)
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc[idx])[:topk]]]

        e = stock_eval(pick, bi, h, use_vwap)
        if e:
            rows.append(dict(tdt=tdt, bdt=bdt, yr=tdt[:4], sp="TR" if tdt<="2024-12-31" else "OOS", l3=nm,
                             codes=",".join(cds[j] for j in pick), names=",".join(cd2nm.get(cds[j], cds[j]) for j in pick),
                             gaps=",".join(f"{OGAP[bi,j]:+.1f}%" for j in pick), fms=",".join(f"{FMCAP[ti,j]:.0f}亿" for j in pick),
                             mx=e[0], d5=e[1], dend=e[2], ma5=e[3], b_mx=b[0], b_d5=b[1], b_end=b[2], b_ma=b[3],
                             ex5=e[1]-b[1], exend=e[2]-b[2], exma=e[3]-b[3], vw_hit=e[4]))
    return pd.DataFrame(rows)

print("\n=== 3. 机器人8环节: 干净原型全量回测 (6年177波段 TRAIN 21-24 vs STRICT OOS 25-26, 120 bps) ===")
PROTOS = [
    ("00_原赛道等权", 1),
    ("RB_P1_仅流动性+剔资金老龙+竞价TopK(纯PIT)", 1),
    ("RB_P2_纯PIT_流动性+剔老龙+竞价(<=6.5%)+放量双秩", 1),
    ("RB_P2_纯PIT_流动性+剔老龙+竞价(<=6.5%)+放量双秩", 2),
    ("RB_P3_纯PIT_仅剔老龙+中盘(<=120亿)+放量竞价", 1),
    ("RB_F1_P2叠飞书蓝字剔坏票(蹭概念与钝化老龙)", 1),
    ("RB_F2_P2叠飞书剔坏票+下划线核心轻加分", 1),
    ("RB_F2_P2叠飞书剔坏票+下划线核心轻加分", 2),
]
for pnm, tk in PROTOS:
    r = run_rb_proto(ws_r, "l3_name", 20, pnm, tk, False)
    tr, oo = r[r.sp=="TR"], r[r.sp=="OOS"]
    # Also 5m VWAP on OOS 2025-2026!
    r_vw = run_rb_proto(ws_r[ws_r.trade_date>="2025-01-01"], "l3_name", 20, pnm, tk, True)
    yd = " ".join(f"{yr}:{g.exend.mean():+4.2f}" for yr, g in r.groupby("yr"))
    print(f"  {pnm:40} Top{tk} | TR(n={len(tr):2d}): MA5={tr.exma.mean():+5.2f}% D20={tr.exend.mean():+5.2f}% | OOS(n={len(oo):2d}): MA5={oo.exma.mean():+5.2f}% D5={oo.ex5.mean():+5.2f}% D20={oo.exend.mean():+5.2f}% (5mVWAP MA5={r_vw.exma.mean():+5.2f}%)")
    if pnm != "00_原赛道等权": print(f"      逐年D20超: [{yd}]")

print("\n=== 4. C1 机器人 23 天实盘窗口 (2025-2026, 120 bps) ===")
for pnm, tk in [("00_原赛道等权",1), ("RB_P2_纯PIT_流动性+剔老龙+竞价(<=6.5%)+放量双秩",1), ("RB_P2_纯PIT_流动性+剔老龙+竞价(<=6.5%)+放量双秩",2), ("RB_F1_P2叠飞书蓝字剔坏票(蹭概念与钝化老龙)",1), ("RB_F2_P2叠飞书剔坏票+下划线核心轻加分",1)]:
    rc = run_rb_proto(c1_r, "l3_name_1", 15, pnm, tk, False)
    rc_vw = run_rb_proto(c1_r, "l3_name_1", 15, pnm, tk, True)
    print(f"  {pnm:42} Top{tk} | 15d={rc.mx.mean():5.2f}% D5={rc.d5.mean():+5.2f}%(超{rc.ex5.mean():+5.2f}%) MA5={rc.ma5.mean():+5.2f}%(超{rc.exma.mean():+5.2f}%) | 5mVWAP MA5={rc_vw.ma5.mean():+5.2f}%")

# Print concrete picks on ALL 2026 C1 Robotics days & recent 2026 Robotics waves (Pure PIT RB_P2 vs Feishu-cleaned RB_F2)
print("\n=== 5. 2026年 机器人逐笔选股验真清单 (RB_P2纯PIT Top1 vs 赛道均值, 120 bps) ===")
rc_p2 = run_rb_proto(ws_r[ws_r.trade_date >= "2026-07-01"], "l3_name", 20, "RB_P2_纯PIT_流动性+剔老龙+竞价(<=6.5%)+放量双秩", 1, False)
rc_f2 = run_rb_proto(ws_r[ws_r.trade_date >= "2026-07-01"], "l3_name", 20, "RB_F2_P2叠飞书剔坏票+下划线核心轻加分", 1, False).set_index(["bdt","l3"])
for _, r in rc_p2.tail(18).iterrows():
    f_row = rc_f2.loc[(r.bdt, r.l3)] if (r.bdt, r.l3) in rc_f2.index else None
    f_str = f" | 飞书版:{f_row['names']}({f_row['ma5']:+.1f}%/20d:{f_row['dend']:+.1f}%)" if f_row is not None else ""
    print(f"  {r.bdt} [{r.l3:10}] PIT:{r.names:5}({r.fms},{r.gaps}) -> MA5={r.ma5:+5.1f}%(赛道{r.b_ma:+5.1f}%) 20d={r.dend:+6.1f}%(赛道{r.b_end:+5.1f}%){f_str}")
print(f"\nDONE RD078 Step 1 in {time.time()-t0:.2f}s")
