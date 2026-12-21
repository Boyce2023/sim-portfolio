#!/opt/homebrew/bin/python3.13
"""RD078 Robotics V1 Verified: Dedicated Robotics (高端制造 8 L3 segments) stock picker.
Zero legacy L-strategy, zero PE/PB/PS/ROE, QFQ + delisted + 120 bps + 5m VWAP slippage + concrete 2026 audit."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd078_robotics_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for l1, segs in raw_p["l1_segments"].items() if "机器人" in l1 for s in segs}
ROBOT_SEGS = sorted(seg_to_codes.keys())
rb_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

nm_df = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["code6","name"]).unique(subset=["code6"], keep="last").collect(engine="streaming")
cd2nm = dict(zip(nm_df["code6"].to_list(), nm_df["name"].to_list()))
nm2cd = {nm: c for c, nm in cd2nm.items()}
def res(nms):
    s = set()
    for n in nms:
        if n in nm2cd: s.add(nm2cd[n]); continue
        h = [c for nm, c in nm2cd.items() if nm.startswith(n) and not nm.startswith(("ST","*ST"))]
        if h: s.add(h[0])
    return s

# Buwen's Feishu robotics blue-note exclusions (pure concept-riders & explicitly fatigued old dragons)
FEISHU_EXCLUDE = res(["襄阳轴承","均胜电子","信质集团","儒竞科技","科力尔","祥明智能","方正电机","中研股份","新瀚新材",
                      "拓普集团","三花智控","绿的谐波","中大力德","汇川技术","柯力传感","蓝思科技","银轮股份","杭叉集团","北自科技"])
FEISHU_UNDERLINED = res(["五洲新春","浙江荣泰","北特科技","新泉股份","铁流股份","双环传动","精锻科技","光洋股份","雷迪克",
                         "兆威机电","征和工业","维宏股份","鸣志电器","峰岹科技","雷赛智能","田中精机",
                         "福莱新材","鹿山新材","安培龙","奥比中光","敏芯股份","凡拓数创","兆丰股份","德马科技","广和通",
                         "杭州柯林","上纬新材","杰克科技","拓斯达"])

def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2020-07-01")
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
C_df = pd.DataFrame(C); MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32); PC = C_df.shift(1).to_numpy(dtype=np.float32)
R60 = (C_df/C_df.shift(60)-1).to_numpy(np.float32); R120 = (C_df/C_df.shift(120)-1).to_numpy(dtype=np.float32)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","is_st","amt_yi","amt_20d_mean","real_free_mcap_yi","fund_hold_pct_float"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2020-12-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
def mkf(col, fill=np.nan, dt=np.float32):
    m = np.full((T,N), fill, dtype=dt); m[ri_f, ci_f] = fc[col].fillna(fill).to_numpy() if fill is not np.nan else fc[col].to_numpy(); return m
IS_ST=mkf("is_st",False,bool); AMT=mkf("amt_yi"); AMT20=mkf("amt_20d_mean"); FMCAP=mkf("real_free_mcap_yi"); FHOLD=mkf("fund_hold_pct_float")
VR5 = (pd.DataFrame(AMT).rolling(5, min_periods=3).mean() / pd.DataFrame(AMT20).replace(0, np.nan)).to_numpy(dtype=np.float32)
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

# 5m 09:35 bars for real VWAP slippage verification
wh = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
b_list = [pl.scan_parquet(wh/f"{c}.parquet").filter(pl.col("hhmm_int")==935).select(["c6","date","open","high","low","close","volume","amount"]).collect() for c in cds if (wh/f"{c}.parquet").exists()]
f_all = pl.scan_parquet(ROOT/"sim-portfolio/data/all_strategies_5m_complete_pit.parquet").filter((pl.col("hhmm_int")==935)&pl.col("c6").is_in(cds)).select(["c6","date","open","high","low","close","volume","amount"]).with_columns([pl.col(x).cast(pl.Float32) for x in ["open","high","low","close"]]+[pl.col(x).cast(pl.Float64) for x in ["volume","amount"]]).collect(engine="streaming")
if len(f_all): b_list.append(f_all)
b935 = pl.concat(b_list, how="vertical").unique(subset=["c6","date"], keep="first").to_pandas() if b_list else pd.DataFrame()
b935_map = {(r.c6, r.date): r for r in b935.itertuples(index=False)} if len(b935) else {}

FRIC = 1.20
ws = pd.read_parquet(RD/"a2_track_wave_starts_5y_pit.parquet")
ws_r = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(ROBOT_SEGS)) & (ws["trade_date"]>="2025-01-01")].copy()
ssot = pd.read_parquet(PROD/"c1_2y_signals_ssot.parquet")
c1_r = ssot[(ssot["c1_buy"]==True) & (ssot["l3_name_1"].isin(ROBOT_SEGS))].copy()

def rk(x, asc=True): return pd.Series(x).rank(ascending=asc, pct=True).fillna(0.5).to_numpy(dtype=np.float64)

def ev_js(jlist, bi, h=20, use_vwap=False):
    o0 = O[bi, jlist].copy(); bdt = dts[bi]; hit = 0
    if use_vwap:
        for ki, j in enumerate(jlist):
            bar = b935_map.get((cds[j], bdt))
            if bar is not None and bar.open > 0:
                vw = (bar.amount/bar.volume) if (bar.volume>0 and bar.amount>0) else (bar.open+bar.high+bar.low+bar.close)/4.0
                if not (0.75*bar.open <= vw <= 1.25*bar.open): vw = (bar.open+bar.high+bar.low+bar.close)/4.0
                o0[ki] = o0[ki] * (vw / bar.open); hit += 1
    end = min(T, bi+h); nd = end-bi; ck = C[bi:end, jlist]
    rm = np.where((ck>0)&np.isfinite(ck), (ck/o0[None,:]-1)*100, np.nan)
    cv = np.nanmean(rm, axis=1)
    if not np.isfinite(cv).any(): return None
    d5 = float(cv[min(4,nd-1)])-FRIC; dend = float(cv[nd-1])-FRIC
    nd15 = min(T, bi+15)-bi; ex = []
    for ci_k, j in enumerate(jlist):
        ek = nd15-1
        for k in range(2, nd15):
            if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and np.isfinite(C[bi+k-1,j]) and np.isfinite(MA5[bi+k-1,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]:
                ek = k; break
        if np.isfinite(rm[ek, ci_k]): ex.append(float(rm[ek, ci_k])-FRIC)
    return (float(np.nanmax(cv)), d5, dend, float(np.mean(ex)), hit) if ex else None

def eval_mode(df_ev, l3_col, h, mode, topk=1, use_vwap=False):
    rows = []
    for _, sr in df_ev.iterrows():
        tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr[l3_col]
        if tdt not in dt2i or bdt not in dt2i: continue
        ti, bi = dt2i[tdt], dt2i[bdt]
        js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
        if not js: continue
        b = ev_js(js, bi, h, False)
        if b is None: continue
        ja = np.array(js, dtype=np.int32)
        fm = FMCAP[ti,ja]; a20 = AMT20[ti,ja]; gap = OGAP[bi,ja]; vr5 = VR5[ti,ja]
        r60 = R60[ti,ja]; br120 = BR120[ti,ja]; zd60 = ZD60[ti,ja]; fh = FHOLD[ti,ja]
        is_ex = np.array([cds[j] in FEISHU_EXCLUDE for j in ja], bool)
        is_ul = np.array([cds[j] in FEISHU_UNDERLINED for j in ja], bool)

        # Liquidity gate: >=20yi & >=1yi (graceful fallback >=15yi & >=0.8yi -> all)
        liq = np.isfinite(fm) & (fm >= 20) & np.isfinite(a20) & (a20 >= 1.0)
        if liq.sum() < 2: liq = np.isfinite(fm) & (fm >= 15) & np.isfinite(a20) & (a20 >= 0.8)
        if not liq.any(): liq = np.ones(len(ja), bool)

        # Clean low-DOF Robotics V1 score:
        # Drivers: 09:25 auction + 5d volume surge + mid-cap (<=120yi) + not 60d top25% stretched + 0-broker blindspot
        # Soft old-dragon penalty (NOT 4-way OR hard-kill!): broker>=7 (-0.8), ZSXQ>=20d (-0.4), fund>=10% (-0.3)
        q75 = np.nanpercentile(r60, 75) if np.isfinite(r60).sum() >= 4 else 999
        not_s60 = ((~np.isfinite(r60)) | (r60 <= q75)).astype(float)
        sc_pit = (1.0 * rk(gap) + 0.6 * rk(vr5) + 0.5 * (np.isfinite(fm) & (fm <= 120)).astype(float)
                  + 0.4 * not_s60 + 0.3 * (br120 == 0).astype(float)
                  - 0.8 * (br120 >= 7).astype(float) - 0.4 * (zd60 >= 20).astype(float) - 0.3 * (np.isfinite(fh) & (fh >= 10)).astype(float))

        if mode == "00_原赛道等权":
            pick = js
        elif mode == "V1_纯PIT(卡流动性+软扣老龙)":
            # Hard-exclude ONLY extreme broker pile-in (>=7) if alternatives exist
            m = liq & (br120 < 7)
            if not m.any(): m = liq
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc_pit[idx])[:topk]]]
        elif mode == "V1_纯PIT(无星球仅研报+盘面)":
            sc_no_z = (1.0*rk(gap) + 0.6*rk(vr5) + 0.5*(np.isfinite(fm)&(fm<=120)).astype(float) + 0.4*not_s60 + 0.3*(br120==0).astype(float) - 0.8*(br120>=7).astype(float))
            m = liq & (br120 < 7)
            if not m.any(): m = liq
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc_no_z[idx])[:topk]]]
        elif mode == "V1_叠飞书剔蹭概念与钝化老龙":
            m = liq & (br120 < 7) & (~is_ex)
            if not m.any(): m = liq & (~is_ex)
            if not m.any(): m = liq
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc_pit[idx])[:topk]]]
        elif mode == "V1_叠飞书剔坏票+下划线轻加分":
            m = liq & (br120 < 7) & (~is_ex)
            if not m.any(): m = liq & (~is_ex)
            if not m.any(): m = liq
            sc_f = sc_pit + 0.35 * is_ul.astype(float)
            idx = np.where(m)[0]
            pick = [int(ja[q]) for q in idx[np.argsort(-sc_f[idx])[:topk]]]

        e = ev_js(pick, bi, h, use_vwap)
        if e:
            rows.append(dict(tdt=tdt, bdt=bdt, yr=tdt[:4], l3=nm,
                             names=",".join(cd2nm.get(cds[j],"") for j in pick),
                             fms=",".join(f"{FMCAP[ti,j]:.0f}亿" for j in pick),
                             gaps=",".join(f"{OGAP[bi,j]:+.1f}%" for j in pick),
                             zd60=",".join(str(int(ZD60[ti,j])) for j in pick),
                             br=",".join(str(int(BR120[ti,j])) for j in pick),
                             ul="★" if any(cds[j] in FEISHU_UNDERLINED for j in pick) else "",
                             mx=e[0], d5=e[1], dend=e[2], ma5=e[3], b_mx=b[0], b_d5=b[1], b_end=b[2], b_ma=b[3],
                             ex5=e[1]-b[1], exend=e[2]-b[2], exma=e[3]-b[3], hit=e[4]))
    return pd.DataFrame(rows)

print("=== RD078 机器人8环节 V1 最终验证 (2025-2026 OOS 90波段, 120 bps + 5m VWAP) ===")
for m, tk in [("00_原赛道等权",1), ("V1_纯PIT(卡流动性+软扣老龙)",1), ("V1_纯PIT(卡流动性+软扣老龙)",2),
              ("V1_纯PIT(无星球仅研报+盘面)",1), ("V1_叠飞书剔蹭概念与钝化老龙",1), ("V1_叠飞书剔坏票+下划线轻加分",1), ("V1_叠飞书剔坏票+下划线轻加分",2)]:
    r = eval_mode(ws_r, "l3_name", 20, m, tk, False)
    rv = eval_mode(ws_r, "l3_name", 20, m, tk, True)
    r25, r26 = r[r.yr=="2025"], r[r.yr=="2026"]
    print(f"  {m:28} Top{tk} | max20={r.mx.mean():5.2f}%(超{r.mx.mean()-r.b_mx.mean():+5.2f}%) D5超={r.ex5.mean():+5.2f}% MA5超={r.exma.mean():+5.2f}% (5mVWAP:{rv.exma.mean():+5.2f}%) | D20超={r.exend.mean():+5.2f}% [25:{r25.exend.mean():+5.2f} 26:{r26.exend.mean():+5.2f}]")

print("\n=== C1 机器人 23 天实盘窗口 (120 bps + 5m VWAP) ===")
for m, tk in [("00_原赛道等权",1), ("V1_纯PIT(卡流动性+软扣老龙)",1), ("V1_叠飞书剔蹭概念与钝化老龙",1), ("V1_叠飞书剔坏票+下划线轻加分",1), ("V1_叠飞书剔坏票+下划线轻加分",2)]:
    rc = eval_mode(c1_r, "l3_name_1", 15, m, tk, False)
    rcv = eval_mode(c1_r, "l3_name_1", 15, m, tk, True)
    print(f"  {m:28} Top{tk} | 15d={rc.mx.mean():5.2f}%(超{rc.mx.mean()-rc.b_mx.mean():+5.2f}%) D5={rc.d5.mean():+5.2f}%(超{rc.ex5.mean():+5.2f}%) MA5={rc.ma5.mean():+5.2f}%(超{rc.exma.mean():+5.2f}%, 5mVWAP={rcv.ma5.mean():+5.2f}%)")

# Per-segment breakdown across all 8 Robotics L3s (2025-2026, 90 waves)
r_pit = eval_mode(ws_r, "l3_name", 20, "V1_纯PIT(卡流动性+软扣老龙)", 1, False)
r_fs = eval_mode(ws_r, "l3_name", 20, "V1_叠飞书剔蹭概念与钝化老龙", 1, False)
r_pit.to_csv(OUT / "rd078_robotics_v1_pit_90waves.csv", index=False)
r_fs.to_csv(OUT / "rd078_robotics_v1_feishu_90waves.csv", index=False)

print("\n=== 分环节拆解 (8个机器人环节全覆盖, 2025-2026) ===")
for seg in ROBOT_SEGS:
    gp = r_pit[r_pit.l3==seg]; gf = r_fs[r_fs.l3==seg]
    print(f"  {seg:12} (n={len(gp):2d}) | 纯PIT: MA5超={gp.exma.mean():+5.2f}% D20超={gp.exend.mean():+5.2f}% | 叠飞书剔坏票: MA5超={gf.exma.mean():+5.2f}% D20超={gf.exend.mean():+5.2f}%")

print("\n=== 2026 下半年逐笔选股清单（供 Buwen 逐只挑刺 · 纯PIT vs 叠飞书剔坏票） ===")
gf_m = r_fs.set_index(["bdt","l3"])
for _, r in r_pit[r_pit.bdt >= "2026-07-01"].iterrows():
    fr = gf_m.loc[(r.bdt, r.l3)]
    diff = "" if fr["names"] == r.names else f" -> 飞书版换:{fr['names']}({fr['fms']},{fr['gaps']}) MA5={fr['ma5']:+.1f}%/20d={fr['dend']:+.1f}%"
    print(f"  {r.bdt} [{r.l3:10}] {r.names:5}{r.ul} ({r.fms},{r.gaps},60d提{r.zd60}天,研{r.br}) | MA5={r.ma5:+5.1f}%(赛道{r.b_ma:+5.1f}%) 20d={r.dend:+6.1f}%(赛道{r.b_end:+5.1f}%){diff}")
print(f"\nDONE in {time.time()-t0:.2f}s")
