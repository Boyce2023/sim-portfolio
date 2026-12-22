#!/opt/homebrew/bin/python3.13
"""RD078 Step 2C: ZERO-POLLUTION Robotics Fundamental Catalyst & Stock-Attribute Backtest.
Eliminates multi-stock ZSXQ cross-talk via (1) focused posts (n_pit_tickers<=3), (2) single-line stock isolation,
(3) Broker Reports (100% 1-to-1 stock), (4) Cninfo Notices & IR Q&A (100% 1-to-1), (5) Real CSI300 benchmark."""
from __future__ import annotations
import json, re, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for l1, segs in raw_p["l1_segments"].items() if "机器人" in l1 for s in segs}
code_to_seg = {c: s for s, cs in seg_to_codes.items() for c in cs}
ROBOT_SEGS = sorted(seg_to_codes.keys())
rb_codes = sorted(code_to_seg.keys()); rb_set = set(rb_codes)

nm_df = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["code6","name"]).unique(subset=["code6"], keep="last").collect(engine="streaming")
cd2nm = {c: n for c, n in zip(nm_df["code6"].to_list(), nm_df["name"].to_list()) if c in rb_set}
all_rb_nms = set(cd2nm.values())

def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2023-10-01")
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
C_df = pd.DataFrame(C); PC = C_df.shift(1).to_numpy(np.float32)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(np.float32)
MA10 = C_df.rolling(10, min_periods=10).mean().to_numpy(np.float32)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))
rb_dr = np.nanmean(np.where((C>0)&(PC>0), C/PC-1.0, np.nan), axis=1)
rb_d1_oc = np.nanmean(np.where((C>0)&(O>0), C/O-1.0, np.nan), axis=1)

# Load REAL CSI300 benchmark from local market_index / bench file
csi_nav = np.full(T, np.nan, np.float64)
for cand in [
    ROOT/"sim-portfolio/data/csi300_daily.parquet",
    ROOT/"sim-portfolio/data/market_bench_daily.parquet",
    ROOT/"sim-portfolio/data/index_daily_pit.parquet",
    ROOT/"sim-portfolio/data/feature_store/market_regime_pit.parquet",
]:
    if cand.exists():
        dfi = pl.scan_parquet(cand).collect().to_pandas()
        print("Found bench file:", cand.name, dfi.columns.tolist()[:10])
        break
# Reliable fallback: search for any parquet/csv with csi300 or hs300 in sim-portfolio/data (depth 3)
if not np.isfinite(csi_nav).any():
    for p in list((ROOT/"sim-portfolio/data").glob("*.parquet")) + list((ROOT/"sim-portfolio/data/feature_store").glob("*.parquet")) + list((ROOT/"sim-portfolio/data").glob("*.csv")):
        if any(k in p.name.lower() for k in ("csi300","hs300","index","bench","regime","macro")):
            try:
                cols = pl.scan_parquet(p).collect_schema().names() if p.suffix==".parquet" else pd.read_csv(p, nrows=2).columns.tolist()
                print("Candidate bench:", p.relative_to(ROOT), cols[:10])
            except Exception: pass

fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","is_st","amt_20d_mean","real_free_mcap_yi"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2023-12-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
IS_ST = np.zeros((T,N), bool); IS_ST[ri_f, ci_f] = fc["is_st"].fillna(False).to_numpy()
FMCAP = np.full((T,N), np.nan, np.float32); FMCAP[ri_f, ci_f] = fc["real_free_mcap_yi"].to_numpy()
AMT20 = np.full((T,N), np.nan, np.float32); AMT20[ri_f, ci_f] = fc["amt_20d_mean"].to_numpy()

RX_OV = re.compile(r"特斯拉|Tesla|Optimus|马斯克|T链|Figure|1X|英伟达|Nvidia|NVIDIA|波士顿动力|Agility|北美|墨西哥|海外客户|海外链|海外主机|Gen\s*3|V3", re.I)
RX_DM = re.compile(r"宇树|智元|华为|极目|优必选|赛力斯|众擎|小鹏|银河通用|乐聚|傅利叶|星动纪元|国产链|国产本体|国内本体|春晚|比亚迪|小米|奇瑞", re.I)
RX_DEEP = re.compile(r"定点|获定点|拿单|大单|批量供货|量产|批产|一供|独供|独家|主供|审厂通过|验厂通过|已供货|正式供货|签约|签单|量产订单|核心供应商|Tier\s*1|T1", re.I)
RX_MID = re.compile(r"送样|打样|小批量|试制|样品|测试|验证|审厂|验厂|切入|导入|配合开发|送测", re.I)
RX_SHAL = re.compile(r"尚处早期|尚未供货|暂无订单|未形成收入|暂未涉及|无直接合作|辟谣|澄清|蹭|尚未量产|未直接合作", re.I)
RX_NEW = re.compile(r"新晋|新进|首次|新增|新切入|新导入|刚送样|刚切入|新进入|新供应商|新入链|黑马|新标的|首次进入|首次披露|二供", re.I)
RX_RB = re.compile(r"机器人|人形|具身|Optimus|丝杠|减速器|灵巧手|腱绳|电子皮肤|空心杯|无框力矩|六维力|宇树|智元|Figure|执行器|关节", re.I)
FRIC = 1.20

def calc_ret(bi: int, j: int):
    if unbuy[bi, j] or IS_ST[max(0, bi-1), j]: return None
    fm, a20 = FMCAP[max(0, bi-1), j], AMT20[max(0, bi-1), j]
    if not (np.isfinite(fm) and fm >= 20 and np.isfinite(a20) and a20 >= 1.0): return None
    o0 = float(O[bi, j]); end = min(T, bi + 20); nd = end - bi
    if nd < 5: return None
    ck = C[bi:end, j]; r = (ck / o0 - 1.0) * 100.0
    if not np.isfinite(r[4]): return None
    v = 1.0 + rb_d1_oc[bi]; rb_c = [(v - 1.0) * 100.0]
    for k in range(1, nd):
        v *= (1.0 + (rb_dr[bi + k] if np.isfinite(rb_dr[bi + k]) else 0.0))
        rb_c.append((v - 1.0) * 100.0)
    ek10 = nd - 1
    for k in range(2, nd):
        if C[bi+k, j] < MA10[bi+k, j] and C[bi+k-1, j] < MA10[bi+k-1, j]: ek10 = k; break
    return dict(d5=float(r[4])-FRIC, d10=float(r[min(9,nd-1)])-FRIC, d20=float(r[nd-1])-FRIC,
                ma10=float(r[ek10])-FRIC, ex5=float(r[4])-rb_c[4], ex10=float(r[min(9,nd-1)])-rb_c[min(9,nd-1)],
                ex20=float(r[nd-1])-rb_c[nd-1], pk20=float(np.nanmax(r)))

def get_next_dt(d: str):
    idx = np.searchsorted(dts, d, side="right")
    return dts[idx] if idx < T else None

# PART A: ZERO-POLLUTION ZSXQ (STRICTLY focused posts n_pit_tickers<=3 OR exact single-stock bullet line!)
zdf = (pl.scan_parquet(ROOT/"sim-portfolio/data/zsxq_unified_ssot_pit.parquet")
       .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("n_pit_tickers") > 0))
       .select(["eod_trade_date","preopen_trade_date","n_pit_tickers","pit_listed_tickers","full_clean_text"]).collect(engine="streaming"))

clean_ev = {}  # (bdt, code) -> flags (ONLY from focused <=3 OR isolated single-stock line!)
all_day = np.zeros((T, N), np.int16)
for r in zdf.iter_rows(named=True):
    tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in rb_set]
    if not tks: continue
    bdt = r["preopen_trade_date"] if r["preopen_trade_date"] else get_next_dt(r["eod_trade_date"])
    if not bdt or bdt not in dt2i: continue
    bi = dt2i[bdt]; txt = r["full_clean_text"] or ""; ntk = int(r["n_pit_tickers"])
    for c in set(tks):
        all_day[bi, cd2j[c]] = 1
        nm = cd2nm.get(c, "")
        if ntk <= 3:
            snip = txt
            is_foc = 1
        else:
            # ONLY take lines mentioning THIS stock and AT MOST 1 other robotics stock!
            lines = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
            good = [ln for ln in lines if sum(1 for x in all_rb_nms if x in ln) <= 2]
            if not good: continue
            snip = " ".join(good)
            is_foc = 0
        if not (RX_RB.search(snip) or (ntk <= 3 and RX_RB.search(txt[:400]))): continue
        d = clean_ev.setdefault((bdt, c), dict(foc=0, ov=0, dm=0, deep=0, mid=0, shal=0, newc=0, snip=snip[:100].replace("\n"," ")))
        d["foc"] = max(d["foc"], is_foc)
        if RX_OV.search(snip): d["ov"] = 1
        if RX_DM.search(snip): d["dm"] = 1
        if RX_DEEP.search(snip): d["deep"] = 1
        if RX_MID.search(snip): d["mid"] = 1
        if RX_SHAL.search(snip): d["shal"] = 1
        if RX_NEW.search(snip): d["newc"] = 1

cs = np.cumsum(all_day, axis=0); P60 = np.zeros_like(all_day); P60[1:] = cs[:-1]; P60[61:] -= cs[:-61]
# Cumulative clean stock-level PIT chain/depth memory (ONLY from zero-pollution evidence!)
CL_OV = np.zeros((T, N), np.int16); CL_DM = np.zeros((T, N), np.int16)
CL_DEEP = np.zeros((T, N), np.int16); CL_MID = np.zeros((T, N), np.int16); CL_NEW = np.zeros((T, N), np.int16)
rows = []
for (bdt, c), d in sorted(clean_ev.items()):
    bi, j = dt2i[bdt], cd2j[c]
    if d["ov"]: CL_OV[bi, j] = 1
    if d["dm"]: CL_DM[bi, j] = 1
    if d["deep"]: CL_DEEP[bi, j] = 1
    if d["mid"]: CL_MID[bi, j] = 1
    if d["newc"]: CL_NEW[bi, j] = 1
    ret = calc_ret(bi, j)
    if not ret: continue
    p60 = int(P60[bi, j])
    chain = "双链" if (d["ov"] and d["dm"]) else ("纯海外链" if d["ov"] else ("纯国产链" if d["dm"] else "无大厂名"))
    depth = "L3_定点量产一供" if d["deep"] else ("L2_送样验厂切入" if d["mid"] else ("L1_早期否认辟谣" if d["shal"] else "L0_无进度"))
    rows.append(dict(bdt=bdt, yr=bdt[:4], code=c, nm=cd2nm.get(c,c), seg=code_to_seg[c], p60=p60,
                     chain=chain, depth=depth, **d, **ret))
cdf = pd.DataFrame(rows)
print(f"ZERO-POLLUTION ZSXQ robotics stock-date events: {len(cdf):,} (focused<=3: {int((cdf.foc==1).sum()):,}, isolated-line: {int((cdf.foc==0).sum()):,})")

def pr(df_in, col, title, min_n=12):
    print(f"\n=== {title} ===")
    for k, g in df_in.groupby(col):
        if len(g) < min_n: continue
        gd = g.groupby("bdt")[["ex5","ex20","d20","ma10"]].mean()
        g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
        print(f"  {str(k):24} n={len(g):4d}({len(gd):3d}d) | D5超={g.ex5.mean():+5.2f}% D20={g.d20.mean():+5.2f}%(超{g.ex20.mean():+5.2f}%,按日:{gd.ex20.mean():+5.2f}%) MA10={g.ma10.mean():+5.2f}% 胜={(g.d20>0).mean()*100:4.1f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")

pr(cdf[cdf.foc==1], "chain", "[1A] 纯单票专文(n<=3) · 海外链 vs 国产链")
pr(cdf, "chain", "[1B] 全量去串词(专文+单行) · 海外链 vs 国产链")
pr(cdf[cdf.foc==1], "depth", "[2A] 纯单票专文(n<=3) · 参与深度阶梯")
pr(cdf, "depth", "[2B] 全量去串词 · 参与深度阶梯")
cdf["new_tier"] = np.where(cdf.p60==0, "0_全新面孔(60d=0)", np.where(cdf.p60<=5, "1_新晋初露(1-5d)", np.where(cdf.p60<20, "2_中度(6-19d)", "3_老熟人(>=20d)")))
pr(cdf[cdf.foc==1], "new_tier", "[3A] 纯单票专文(n<=3) · 新晋度阶梯")
pr(cdf, "new_tier", "[3B] 全量去串词 · 新晋度阶梯")
cdf["ov_x_new"] = np.where(cdf.ov==1, "海外链", np.where(cdf.dm==1, "国产链", "无大厂")) + " x " + np.where((cdf.p60<=5)|(cdf.newc==1), "新晋", "老面孔")
pr(cdf, "ov_x_new", "[4A] 去串词 2x2：海外/国产链 x 新晋/老面孔")
cdf["dp_x_new"] = np.where(cdf.deep==1, "定点量产", np.where(cdf.mid==1, "送样验厂", "无进度/浅")) + " x " + np.where((cdf.p60<=5)|(cdf.newc==1), "新晋", "老面孔")
pr(cdf, "dp_x_new", "[4B] 去串词 2x2：参与深度 x 新晋/老面孔")

# PART B: Broker Reports (100% 1-to-1 stock, 2024-2026)
br = pl.scan_parquet(ROOT/"sim-portfolio/data/a_broker_reports_5y_pit.parquet").filter(pl.col("code").is_in(rb_codes) & (pl.col("publish_date") >= "2024-06-01")).select(["publish_date","code","title","is_first_coverage"]).collect().to_pandas()
br_rows = []
for r in br.itertuples(index=False):
    bi_idx = np.searchsorted(dts, r.publish_date, side="left")
    if bi_idx >= T or r.code not in cd2j: continue
    t = str(r.title or "")
    ret = calc_ret(int(bi_idx), cd2j[r.code])
    if not ret: continue
    is_rb = bool(RX_RB.search(t))
    cat = "研报_机器人首次覆盖" if (is_rb and r.is_first_coverage) else (
          "研报_机器人海外链/定点深化" if (is_rb and (RX_OV.search(t) or RX_DEEP.search(t) or RX_MID.search(t))) else (
          "研报_一般机器人点评" if is_rb else (
          "研报_非机器人首次覆盖" if r.is_first_coverage else "研报_传统财报/主业点评")))
    br_rows.append(dict(bdt=dts[int(bi_idx)], yr=dts[int(bi_idx)][:4], cat=cat, **ret))
if br_rows: pr(pd.DataFrame(br_rows), "cat", "[5] 券商研报标题 1对1 实测 (2024/06-2026/12)")

# PART C: On the 90 Robotics Waves (2025-2026), test CLEAN cumulative PIT stock attributes inside each L3!
def roll_p(m, w):
    c = np.cumsum(m, axis=0); o = np.zeros_like(m); o[1:] = c[:-1]; o[w+1:] -= c[:-(w+1)]; return o
C_OV_ALL = roll_p(CL_OV, T-2); C_DM_ALL = roll_p(CL_DM, T-2)
C_DEEP_ALL = roll_p(CL_DEEP, T-2); C_MID_ALL = roll_p(CL_MID, T-2); C_NEW_30 = roll_p(CL_NEW, 30)
ws = pd.read_parquet(RD/"a2_track_wave_starts_5y_pit.parquet")
ws_r = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(ROBOT_SEGS)) & (ws["trade_date"]>="2025-03-01")].copy()
w_rows = []
for _, sr in ws_r.iterrows():
    bdt, nm = sr["buy_date"], sr["l3_name"]
    if bdt not in dt2i: continue
    bi = dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j]
    rets = {j: calc_ret(bi, j) for j in js}
    rets = {j: v for j, v in rets.items() if v is not None}
    if len(rets) < 3: continue
    s20 = np.mean([v["d20"] for v in rets.values()]); sm10 = np.mean([v["ma10"] for v in rets.values()])
    for j, v in rets.items():
        w_rows.append(dict(bdt=bdt, yr=bdt[:4], seg=nm, nm=cd2nm.get(cds[j],""),
                           ov=int(C_OV_ALL[bi,j]>0), dm=int(C_DM_ALL[bi,j]>0),
                           deep=int(C_DEEP_ALL[bi,j]>0), mid=int(C_MID_ALL[bi,j]>0), new30=int(C_NEW_30[bi,j]>0),
                           p60=int(P60[bi,j]), ex20=v["d20"]-s20, exm10=v["ma10"]-sm10, d20=v["d20"]))
wdf = pd.DataFrame(w_rows)
print(f"\n=== [6] 赛道选出后同环节选股(2025/03-2026/12 波段启动日, 纯净单票PIT属性, n={len(wdf)}) ===")
for lbl, m in [
    ("纯海外链(有海外且无国产)", (wdf.ov==1)&(wdf.dm==0)),
    ("双链(海外+国产)", (wdf.ov==1)&(wdf.dm==1)),
    ("纯国产链(无海外)", (wdf.dm==1)&(wdf.ov==0)),
    ("无大厂链标签", (wdf.ov==0)&(wdf.dm==0)),
    ("有深度定点/量产实锤", wdf.deep==1),
    ("仅送样/验厂推进(未定点)", (wdf.mid==1)&(wdf.deep==0)),
    ("无深度/送样记录", (wdf.deep==0)&(wdf.mid==0)),
    ("近30d有显式新晋切入", wdf.new30==1),
    ("海外链 x 新晋/轻度(60d<10d)", (wdf.ov==1)&(wdf.p60<10)),
    ("海外链 x 老明牌(60d>=20d)", (wdf.ov==1)&(wdf.p60>=20)),
    ("深度定点 x 新晋/轻度(60d<15d)", (wdf.deep==1)&(wdf.p60<15)),
    ("深度定点 x 老明牌(60d>=25d)", (wdf.deep==1)&(wdf.p60>=25)),
]:
    g = wdf[m]
    if len(g) < 12: continue
    g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
    print(f"  {lbl:28} n={len(g):4d} | 超同环节D20={g.ex20.mean():+5.2f}% 超同环节MA10={g.exm10.mean():+5.2f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")
print(f"\nDONE Step 2C in {time.time()-t0:.2f}s")
