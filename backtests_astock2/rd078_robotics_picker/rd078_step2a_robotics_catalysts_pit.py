#!/opt/homebrew/bin/python3.13
"""RD078 Step 2A: Robotics Fundamental Catalyst Backtest (100% PIT, zero bias).
Tests: (1) Message types, (2) Overseas vs Domestic chain, (3) Depth of participation,
(4) Newcomer vs Old-familiar, (5) 2x2 interactions + Notices/IR-QA + Wave-day stock selection."""
from __future__ import annotations
import json, re, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd078_robotics_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for l1, segs in raw_p["l1_segments"].items() if "机器人" in l1 for s in segs}
code_to_seg = {c: s for s, cs in seg_to_codes.items() for c in cs}
ROBOT_SEGS = sorted(seg_to_codes.keys())
rb_codes = sorted(code_to_seg.keys())
rb_set = set(rb_codes)

nm_df = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["code6","name"]).unique(subset=["code6"], keep="last").collect(engine="streaming")
cd2nm = {c: n for c, n in zip(nm_df["code6"].to_list(), nm_df["name"].to_list()) if c in rb_set}

# Load QFQ daily prices (incl. delisted) + CSI300 benchmark
def load_px(p: Path) -> pl.DataFrame:
    return (pl.scan_parquet(p).select(["ticker","date","open","close","qfq_factor"]).filter(pl.col("date").cast(pl.String).str.slice(0,10)>="2024-06-01")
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

# Equal-weight Robotics 128-stock daily nav & CSI300
rb_dr = np.nanmean(np.where((C>0)&(PC>0), C/PC-1.0, np.nan), axis=1)
rb_nav = np.cumprod(1.0 + np.nan_to_num(rb_dr, nan=0.0))
rb_d1_oc = np.nanmean(np.where((C>0)&(O>0), C/O-1.0, np.nan), axis=1)

# Liquidity & ST PIT
fc = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["date","code6","is_st","amt_20d_mean","real_free_mcap_yi"]).filter((pl.col("date").cast(pl.String).str.slice(0,10)>="2024-09-01")&pl.col("code6").is_in(cds)).with_columns(pl.col("date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming").to_pandas()
fc = fc[fc["dt"].isin(dt2i)&fc["code6"].isin(cd2j)]
ri_f, ci_f = fc["dt"].map(dt2i).to_numpy(np.int32), fc["code6"].map(cd2j).to_numpy(np.int32)
IS_ST = np.zeros((T,N), bool); IS_ST[ri_f, ci_f] = fc["is_st"].fillna(False).to_numpy()
FMCAP = np.full((T,N), np.nan, np.float32); FMCAP[ri_f, ci_f] = fc["real_free_mcap_yi"].to_numpy()
AMT20 = np.full((T,N), np.nan, np.float32); AMT20[ri_f, ci_f] = fc["amt_20d_mean"].to_numpy()

# Regex taxonomy (strictly neutral, mutually auditable)
RX_OVERSEAS = re.compile(r"特斯拉|Tesla|Optimus|马斯克|T链|Figure|1X|英伟达|Nvidia|NVIDIA|波士顿动力|Agility|北美|墨西哥|海外客户|海外链|海外主机|Gen\s*3|V3", re.I)
RX_DOMESTIC = re.compile(r"宇树|智元|华为|极目|优必选|赛力斯|众擎|小鹏|银河通用|乐聚|傅利叶|星动纪元|国产链|国产本体|国内本体|春晚|比亚迪机器人|小米机器人|奇瑞机器人", re.I)
RX_DEEP = re.compile(r"定点|获定点|拿单|大单|批量供货|量产|批产|一供|独供|独家供|主供|审厂通过|验厂通过|已供货|正式供货|签约|签单|量产订单|核心供应商|Tier\s*1", re.I)
RX_MID = re.compile(r"送样|打样|小批量|试制|样品|测试|验证|审厂|验厂|切入|导入|配合开发|审厂中|送测", re.I)
RX_SHALLOW = re.compile(r"尚处早期|尚未供货|暂无订单|未形成收入|暂未涉及|无直接合作|布局|研发阶段|探讨|互动易|蹭|辟谣|澄清", re.I)
RX_NEWCOMER = re.compile(r"新晋|新进|首次|新增|新切入|新导入|刚送样|刚切入|新进入|新供应商|二供|新入链|黑马|新标的|首次进入|首次披露", re.I)
RX_TECH = re.compile(r"灵巧手|腱绳|电子皮肤|触觉传感器|六维力|谐波|行星滚柱丝杠|滚柱丝杠|磨床|PEEK|轻量化|无框力矩|空心杯|轴向磁通|镁合金|减速器|执行器|线性关节|旋转关节", re.I)
RX_EARN = re.compile(r"业绩预告|净利润|扣非|营收|中报|年报|一季报|三季报|业绩快报|盈利能力", re.I)
RX_POLICY = re.compile(r"工信部|政策|补贴|世界机器人|大会|展会|白皮书|国家标准|具身智能规划", re.I)
RX_ROBOT_CTX = re.compile(r"机器人|人形|具身|Optimus|丝杠|减速器|灵巧手|腱绳|电子皮肤|空心杯|无框力矩|六维力|宇树|智元|Figure|执行器|关节", re.I)
FRIC = 1.20

# 1. Extract PIT ZSXQ robotics stock-date events (focused fulltext or +/-180 char local window!)
zdf = (pl.scan_parquet(ROOT/"sim-portfolio/data/zsxq_unified_ssot_pit.parquet")
       .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("n_pit_tickers") > 0))
       .select(["eod_trade_date","preopen_trade_date","clean_session_bucket","n_pit_tickers","pit_listed_tickers","full_clean_text","is_minutes","is_order_cat","is_broker_report"])
       .collect(engine="streaming"))

def get_next_dt(d: str) -> str | None:
    idx = np.searchsorted(dts, d, side="right")
    return dts[idx] if idx < T else None

def extract_snippet(txt: str, code: str, nm: str, n_tk: int) -> str:
    if n_tk <= 5 or len(txt) <= 450:
        return txt
    spans = []
    for kw in (nm, code):
        if not kw: continue
        start = 0
        while True:
            pos = txt.find(kw, start)
            if pos < 0: break
            spans.append(txt[max(0, pos - 180): min(len(txt), pos + 220)])
            start = pos + len(kw)
            if len(spans) >= 4: break
    return "\n".join(spans) if spans else txt[:300]

# Aggregate PIT ZSXQ features per (buy_date, code) AND track rolling 60d prior robotics-mention days!
z_ev = {}  # (bdt, code) -> dict of flags & sample text
for r in zdf.iter_rows(named=True):
    tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in rb_set]
    if not tks: continue
    bdt = r["preopen_trade_date"] if r["preopen_trade_date"] else get_next_dt(r["eod_trade_date"])
    if not bdt or bdt not in dt2i: continue
    txt = r["full_clean_text"] or ""
    ntk = int(r["n_pit_tickers"])
    for c in set(tks):
        snip = extract_snippet(txt, c, cd2nm.get(c, ""), ntk)
        # Keep only posts with robotics context OR focused robotics stock mention
        is_rb_ctx = bool(RX_ROBOT_CTX.search(snip)) or bool(RX_ROBOT_CTX.search(txt[:300]))
        if not is_rb_ctx: continue
        key = (bdt, c)
        d = z_ev.get(key)
        if d is None:
            d = dict(ov=0, dm=0, deep=0, mid=0, shal=0, newc=0, tech=0, earn=0, pol=0, cnt=0, snip=snip[:140].replace("\n"," "))
            z_ev[key] = d
        d["cnt"] += 1
        if RX_OVERSEAS.search(snip): d["ov"] = 1
        if RX_DOMESTIC.search(snip): d["dm"] = 1
        if RX_DEEP.search(snip): d["deep"] = 1
        if RX_MID.search(snip): d["mid"] = 1
        if RX_SHALLOW.search(snip): d["shal"] = 1
        if RX_NEWCOMER.search(snip): d["newc"] = 1
        if RX_TECH.search(snip): d["tech"] = 1
        if RX_EARN.search(snip): d["earn"] = 1
        if RX_POLICY.search(snip): d["pol"] = 1

# Build PIT daily ZSXQ robotics-mention matrix -> prior 60d count (strictly < bi!)
Z_DAY = np.zeros((T, N), np.int16)
Z_OV = np.zeros((T, N), np.int16); Z_DM = np.zeros((T, N), np.int16)
Z_DEEP = np.zeros((T, N), np.int16); Z_MID = np.zeros((T, N), np.int16); Z_NEW = np.zeros((T, N), np.int16)
for (bdt, c), d in z_ev.items():
    bi, j = dt2i[bdt], cd2j[c]
    Z_DAY[bi, j] = 1
    if d["ov"]: Z_OV[bi, j] = 1
    if d["dm"]: Z_DM[bi, j] = 1
    if d["deep"]: Z_DEEP[bi, j] = 1
    if d["mid"]: Z_MID[bi, j] = 1
    if d["newc"]: Z_NEW[bi, j] = 1

def roll_prior(m, w):
    cs = np.cumsum(m, axis=0); o = np.zeros_like(m); o[1:] = cs[:-1]; o[w+1:] -= cs[:-(w+1)]; return o

Z_PRIOR60 = roll_prior(Z_DAY, 60)
Z_PRIOR_ALL = roll_prior(Z_DAY, T - 2)
Z_OV_30 = roll_prior(Z_OV, 30); Z_DM_30 = roll_prior(Z_DM, 30)
Z_OV_ALL = roll_prior(Z_OV, T - 2); Z_DM_ALL = roll_prior(Z_DM, T - 2)
Z_DEEP_30 = roll_prior(Z_DEEP, 30); Z_MID_30 = roll_prior(Z_MID, 30); Z_NEW_15 = roll_prior(Z_NEW, 15)

def calc_stock_ret(bi: int, j: int):
    if unbuy[bi, j] or IS_ST[max(0, bi-1), j]: return None
    fm, a20 = FMCAP[max(0, bi-1), j], AMT20[max(0, bi-1), j]
    if not (np.isfinite(fm) and fm >= 20 and np.isfinite(a20) and a20 >= 1.0): return None
    o0 = float(O[bi, j]); end = min(T, bi + 20); nd = end - bi
    if nd < 5: return None
    ck = C[bi:end, j]; r = (ck / o0 - 1.0) * 100.0
    if not np.isfinite(r[4]): return None
    # Benchmark Robotics 128 equal-weight from bi open
    rb_end = [rb_d1_oc[bi]]
    v = 1.0 + rb_d1_oc[bi]
    rb_c = [(v - 1.0) * 100.0]
    for k in range(1, nd):
        v *= (1.0 + (rb_dr[bi + k] if np.isfinite(rb_dr[bi + k]) else 0.0))
        rb_c.append((v - 1.0) * 100.0)
    # MA5-2d and MA10-2d exits
    ek5 = min(nd - 1, 14)
    for k in range(2, min(nd, 15)):
        if C[bi+k, j] < MA5[bi+k, j] and C[bi+k-1, j] < MA5[bi+k-1, j]: ek5 = k; break
    ek10 = nd - 1
    for k in range(2, nd):
        if C[bi+k, j] < MA10[bi+k, j] and C[bi+k-1, j] < MA10[bi+k-1, j]: ek10 = k; break
    d5 = float(r[4]) - FRIC; d10 = float(r[min(9, nd-1)]) - FRIC; d20 = float(r[nd-1]) - FRIC
    ma5 = float(r[ek5]) - FRIC; ma10 = float(r[ek10]) - FRIC
    ex5 = float(r[4]) - rb_c[4]; ex10 = float(r[min(9, nd-1)]) - rb_c[min(9, nd-1)]; ex20 = float(r[nd-1]) - rb_c[nd-1]
    return dict(d5=d5, d10=d10, d20=d20, ma5=ma5, ma10=ma10, ex5=ex5, ex10=ex10, ex20=ex20, pk20=float(np.nanmax(r)))

# Build full stock-event dataframe from PIT ZSXQ robotics mentions
ev_rows = []
for (bdt, c), d in sorted(z_ev.items()):
    bi, j = dt2i[bdt], cd2j[c]
    ret = calc_stock_ret(bi, j)
    if ret is None: continue
    p60 = int(Z_PRIOR60[bi, j]); pall = int(Z_PRIOR_ALL[bi, j])
    chain = "双链(海外+国产)" if (d["ov"] and d["dm"]) else ("纯海外链" if d["ov"] else ("纯国产链" if d["dm"] else "泛机器人(无大厂名)"))
    depth = "L3_定点/量产/一供" if d["deep"] else ("L2_送样/验厂/切入" if d["mid"] else ("L1_早期/互动易/辟谣" if d["shal"] else "L0_无进度词"))
    new_b = "A_新面孔(60d=0天)" if p60 == 0 else ("B_初露头角(1-5天)" if p60 <= 5 else ("C_熟悉(6-19天)" if p60 < 20 else "D_老熟人(>=20天)"))
    ev_rows.append(dict(bdt=bdt, yr=bdt[:4], code=c, nm=cd2nm.get(c, c), seg=code_to_seg[c],
                        ov=d["ov"], dm=d["dm"], deep=d["deep"], mid=d["mid"], shal=d["shal"],
                        newc=d["newc"], tech=d["tech"], earn=d["earn"], pol=d["pol"], cnt=d["cnt"],
                        p60=p60, pall=pall, chain=chain, depth=depth, new_b=new_b, snip=d["snip"], **ret))
edf = pd.DataFrame(ev_rows)
print(f"Total PIT buyable ZSXQ robotics stock-date events (2025-2026, liq>=20yi/1yi): {len(edf):,} across {edf.code.nunique()} stocks")

def summ_group(df_in: pd.DataFrame, col: str, min_n: int = 15):
    # D15: also compute date-equal-weight mean to avoid single-day clustering illusion!
    for k, g in df_in.groupby(col):
        if len(g) < min_n: continue
        g_dt = g.groupby("bdt")[["d5","d20","ma5","ma10","ex5","ex20"]].mean()
        g25 = g[g.yr=="2025"]; g26 = g[g.yr=="2026"]
        print(f"  {str(k):22} n={len(g):4d}({len(g_dt):3d}天) | D5={g.d5.mean():+5.2f}%(超{g.ex5.mean():+5.2f}%) D20={g.d20.mean():+5.2f}%(超{g.ex20.mean():+5.2f}%,按日:{g_dt.ex20.mean():+5.2f}%) MA10={g.ma10.mean():+5.2f}% 胜率={(g.d20>0).mean()*100:4.1f}% | [25超20:{g25.ex20.mean():+5.2f}% 26超20:{g26.ex20.mean():+5.2f}%]")

print("\n=== [TEST 1] 机器人最在意什么基本面消息类型？(按单票PIT消息标签) ===")
for lbl, cond in [
    ("海外链(Tesla/Figure/NV)", edf.ov == 1),
    ("国产链(宇树/智元/华为等)", edf.dm == 1),
    ("深度定点/量产/一供/签约", edf.deep == 1),
    ("送样/打样/验厂/切入推进", edf.mid == 1),
    ("新硬件技术路线(灵巧手/皮肤等)", edf.tech == 1),
    ("显式新晋/首次/新切入词", edf.newc == 1),
    ("传统财报/业绩预告", edf.earn == 1),
    ("政策/大会/展会/标准", edf.pol == 1),
    ("早期/互动易/辟谣/无订单", edf.shal == 1),
    ("纯非基本面(无上述催化词)", (edf.ov==0)&(edf.dm==0)&(edf.deep==0)&(edf.mid==0)&(edf.tech==0)&(edf.earn==0)&(edf.pol==0)),
]:
    g = edf[cond]; g_dt = g.groupby("bdt")[["ex5","ex20","d20","ma10"]].mean()
    g25 = g[g.yr=="2025"]; g26 = g[g.yr=="2026"]
    print(f"  {lbl:24} n={len(g):4d}({len(g_dt):3d}天) | D5超={g.ex5.mean():+5.2f}% D20={g.d20.mean():+5.2f}%(超{g.ex20.mean():+5.2f}%,按日:{g_dt.ex20.mean():+5.2f}%) MA10={g.ma10.mean():+5.2f}% 胜={(g.d20>0).mean()*100:4.1f}% | [25:{g25.ex20.mean():+5.2f} 26:{g26.ex20.mean():+5.2f}]")

print("\n=== [TEST 2] 海外链 vs 国产链 vs 双链 vs 泛机器人 ===")
summ_group(edf, "chain")

print("\n=== [TEST 3] 参与深度阶梯 (定点量产 vs 送样验证 vs 早期蹭概念 vs 无进度) ===")
summ_group(edf, "depth")

print("\n=== [TEST 4] 新晋度阶梯 (客观60d零提及新面孔 vs 老熟人 + 文本新晋词) ===")
summ_group(edf, "new_b")
edf["is_new_combo"] = np.where((edf.p60 <= 3) | (edf.newc == 1), "新晋/初露(<=3d或新晋词)", "非新晋老面孔(>3d且无新晋词)")
summ_group(edf, "is_new_combo")

print("\n=== [TEST 5A] 2x2 交互：海外/国产链 x 新晋/老面孔 ===")
edf["chain_x_new"] = edf["chain"].str.slice(0, 4) + " x " + np.where(edf.p60 <= 5, "新晋(<=5d)", np.where(edf.p60 >= 20, "老熟人(>=20d)", "中度(6-19d)"))
summ_group(edf, "chain_x_new", min_n=15)

print("\n=== [TEST 5B] 2x2 交互：参与深度 x 新晋度 ===")
edf["depth_x_new"] = edf["depth"].str.slice(0, 5) + " x " + np.where((edf.p60 <= 5) | (edf.newc == 1), "新晋", "老面孔")
summ_group(edf, "depth_x_new", min_n=15)

print("\n=== [TEST 5C] 2x2 交互：海外/国产链 x 参与深度 ===")
edf["chain_x_depth"] = np.where(edf.ov==1, "含海外链", np.where(edf.dm==1, "仅国产链", "无大厂链")) + " x " + np.where(edf.deep==1, "深度定点量产", np.where(edf.mid==1, "送样验证", "浅度/无进度"))
summ_group(edf, "chain_x_depth", min_n=15)

# TEST 6: Independent Cross-Validation on Official Exchange Notices & IR Q&A (2024-2026)
print("\n=== [TEST 6] 官方一手验证：巨潮公告(notices) & 互动易(ir_qa) 机器人实质事件 ===")
ph = ",".join("?" * len(rb_codes))
conn = sqlite3.connect(f"file:{ROOT/'sim-portfolio/data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
nots = conn.execute(f"SELECT trade_date_avail, sec_code, title FROM notices WHERE sec_code IN ({ph}) AND trade_date_avail >= '2024-09-01'", rb_codes).fetchall()
conn.close()
not_rows = []
for dt, c, ttl in nots:
    if dt not in dt2i or c not in cd2j: continue
    t = ttl or ""
    if not re.search(r"机器人|人形|具身|丝杠|减速器|执行器|灵巧手|传感器|电机|海外|墨西哥|泰国|北美|定点|中标|合资|收购|对外投资|产能|扩产", t): continue
    cat = "公告_定点/中标/大单" if re.search(r"定点|中标|重大合同|框架协议|供货", t) else (
          "公告_海外建厂/扩产/投资" if re.search(r"墨西哥|泰国|海外|美国|越南|设立子公司|对外投资|扩产|新建项目|生产基地", t) else (
          "公告_并购/收购/合资" if re.search(r"收购|并购|合资|增资|股权", t) else "公告_其他机器人相关"))
    ret = calc_stock_ret(dt2i[dt], cd2j[c])
    if ret: not_rows.append(dict(bdt=dt, yr=dt[:4], code=c, nm=cd2nm.get(c,c), cat=cat, ttl=t[:40], **ret))
if not_rows: summ_group(pd.DataFrame(not_rows), "cat", min_n=8)

conn = sqlite3.connect(f"file:{ROOT/'sim-portfolio/data/cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
qas = conn.execute(f"SELECT trade_date_avail, sec_code, title, full_text FROM ir_qa WHERE sec_code IN ({ph}) AND trade_date_avail >= '2024-09-01'", rb_codes).fetchall()
conn.close()
qa_rows = []
for dt, c, ttl, ftxt in qas:
    if dt not in dt2i or c not in cd2j: continue
    t = (ttl or "") + " " + (ftxt or "")
    if not RX_ROBOT_CTX.search(t): continue
    cat = "互动易_实锤定点/供货/送样" if (RX_DEEP.search(t) or RX_MID.search(t)) and not re.search(r"尚未|暂无|没有|未向|不涉及", t) else "互动易_打太极/尚处早期/否认"
    ret = calc_stock_ret(dt2i[dt], cd2j[c])
    if ret: qa_rows.append(dict(bdt=dt, yr=dt[:4], code=c, nm=cd2nm.get(c,c), cat=cat, **ret))
if qa_rows: summ_group(pd.DataFrame(qa_rows), "cat", min_n=8)

# TEST 7: Wave-Start Stock Selection Lift (On the exact 90 Robotics waves of 2025-2026!)
print("\n=== [TEST 7] 赛道选出后的个股筛选：在 2025-2026 90 个机器人波段启动日，近 30 天 PIT 催化标签谁跑赢同环节？ ===")
ws = pd.read_parquet(RD/"a2_track_wave_starts_5y_pit.parquet")
ws_r = ws[(ws["is_wave_start"]==True) & (ws["l3_name"].isin(ROBOT_SEGS)) & (ws["trade_date"]>="2025-02-20")].copy()
w_rows = []
for _, sr in ws_r.iterrows():
    bdt, nm = sr["buy_date"], sr["l3_name"]
    if bdt not in dt2i: continue
    bi = dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes[nm] if c in cd2j]
    rets = {j: calc_stock_ret(bi, j) for j in js}
    rets = {j: v for j, v in rets.items() if v is not None}
    if len(rets) < 3: continue
    seg_d20 = np.mean([v["d20"] for v in rets.values()])
    seg_m10 = np.mean([v["ma10"] for v in rets.values()])
    for j, v in rets.items():
        w_rows.append(dict(
            bdt=bdt, yr=bdt[:4], seg=nm, code=cds[j], nm=cd2nm.get(cds[j],""),
            ov30=int(Z_OV_30[bi, j]>0), dm30=int(Z_DM_30[bi, j]>0),
            ov_all=int(Z_OV_ALL[bi, j]>0), dm_all=int(Z_DM_ALL[bi, j]>0),
            deep30=int(Z_DEEP_30[bi, j]>0), mid30=int(Z_MID_30[bi, j]>0), new15=int(Z_NEW_15[bi, j]>0),
            p60=int(Z_PRIOR60[bi, j]), d20=v["d20"], ma10=v["ma10"],
            ex_seg_d20=v["d20"] - seg_d20, ex_seg_m10=v["ma10"] - seg_m10,
            ex5=v["ex5"], ex20=v["d20"] - seg_d20, d5=v["d5"]
        ))
wdf = pd.DataFrame(w_rows)
for lbl, m in [
    ("波段前30d有海外链催化", wdf.ov30==1),
    ("波段前30d仅国产链(无海外)", (wdf.dm30==1)&(wdf.ov30==0)),
    ("历史PIT累计归属海外链", wdf.ov_all==1),
    ("历史PIT仅国产链(无海外)", (wdf.dm_all==1)&(wdf.ov_all==0)),
    ("波段前30d有定点/量产深度催化", wdf.deep30==1),
    ("波段前30d有送样/验厂推进", wdf.mid30==1),
    ("波段前15d有新晋/首次切入催化", wdf.new15==1),
    ("海外链 x 新晋/轻度(60d<10d)", (wdf.ov_all==1)&(wdf.p60<10)),
    ("海外链 x 老明牌(60d>=20d)", (wdf.ov_all==1)&(wdf.p60>=20)),
    ("深度(定点/送样) x 新晋(60d<10d)", ((wdf.deep30==1)|(wdf.mid30==1))&(wdf.p60<10)),
    ("深度(定点/送样) x 老明牌(60d>=20d)", ((wdf.deep30==1)|(wdf.mid30==1))&(wdf.p60>=20)),
]:
    g = wdf[m]
    if len(g) < 10: continue
    g25, g26 = g[g.yr=="2025"], g[g.yr=="2026"]
    print(f"  {lbl:30} n={len(g):4d} | 超同环节D20={g.ex_seg_d20.mean():+5.2f}% 超同环节MA10={g.ex_seg_m10.mean():+5.2f}% | [25:{g25.ex_seg_d20.mean():+5.2f} 26:{g26.ex_seg_d20.mean():+5.2f}]")

# Extreme top-5 audit (Q8 mandatory check)
print("\n=== [Q8 极值前5笔抽核] ===")
for _, r in edf.nlargest(5, "d20").iterrows():
    print(f"  {r.bdt} {r.code} {r.nm:5} [{r.seg:10}] D20={r.d20:+6.1f}% | {r.chain} | {r.depth} | p60={r.p60} | {r.snip[:60]}")
print(f"\nDONE Step 2A in {time.time()-t0:.2f}s")
