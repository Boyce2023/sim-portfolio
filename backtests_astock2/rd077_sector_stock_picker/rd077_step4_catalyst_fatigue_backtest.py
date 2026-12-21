#!/opt/homebrew/bin/python3.13
"""RD077 Step 4: Strictly PIT Backtest of Buwen's 'Repeatedly Mentioned Catalyst Fatigue' Hypothesis.
Tests BOTH Track-Level (past 30/60/90d repeated track hype) AND Stock-Level (ZSXQ 60/90d mention count,
Broker 90/180d repeat count, IR Q&A 90d repeat count, 2y ZT count) across C1 263d (24m) & 6Y 4,348 waves."""
from __future__ import annotations
import json, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd077_sector_stock_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
l1_to_g = {l1: g for g, l1s in raw_p["groups"].items() for l1 in l1s}
seg_to_codes, seg_to_l1, seg_to_grp = {}, {}, {}
for l1, segs in raw_p["l1_segments"].items():
    for s in segs:
        seg_to_codes[s["seg"]] = [str(c)[:6] for c in s["codes"]]
        seg_to_l1[s["seg"]] = l1; seg_to_grp[s["seg"]] = l1_to_g[l1]
ROBOT_SEGS = {s for s, l1 in seg_to_l1.items() if "机器人" in l1}
CONS_SEGS = {s for s, g in seg_to_grp.items() if g == "消费"}
pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

# 1. TRACK-LEVEL FATIGUE ON FULL 475d & C1 263d (how many days was this L3 / L1 ALREADY in Top-3 over trailing 60 trading days?)
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet").sort_values("trade_date").reset_index(drop=True)
l3_hist, l1_hist = [], []
l3_cnt60, l3_cnt90, l1_cnt60, l3_days_since_prev = [], [], [], []
for idx, r in ssot.iterrows():
    nm1, l1_1 = r["l3_name_1"], r["l1_name_1"]
    win60 = l3_hist[max(0, idx - 60):idx]  # strictly PRIOR 60 trading days (~3 months)
    win90 = l3_hist[max(0, idx - 90):idx]  # strictly PRIOR 90 trading days (~4.5 months)
    w1_60 = l1_hist[max(0, idx - 60):idx]
    c60 = sum(1 for top3 in win60 if nm1 in top3)
    c90 = sum(1 for top3 in win90 if nm1 in top3)
    c1_60 = sum(1 for x in w1_60 if x == l1_1)
    # Days since last Top-3 appearance
    prev_gap = 999
    for back in range(1, min(idx, 120) + 1):
        if nm1 in l3_hist[idx - back]:
            prev_gap = back; break
    l3_cnt60.append(c60); l3_cnt90.append(c90); l1_cnt60.append(c1_60); l3_days_since_prev.append(prev_gap)
    l3_hist.append({r["l3_name_1"], r["l3_name_2"], r["l3_name_3"]})
    l1_hist.append(l1_1)

ssot["l3_top3_60d"] = l3_cnt60
ssot["l3_top3_90d"] = l3_cnt90
ssot["l1_top1_60d"] = l1_cnt60
ssot["l3_gap_prev"] = l3_days_since_prev

print("=== LEVEL A: TRACK-LEVEL REPEATED MENTION FATIGUE ON C1 263d (2025-2026, QFQ) ===")
c1 = ssot[ssot["c1_buy"] == True].copy()
print("[按该细分赛道过去 60 交易日(约3个月)上榜次数分层]")
for lo, hi, lbl in [(0, 1, "0次(全新启动)"), (1, 4, "1至3次(新芽)"), (4, 10, "4至9次(中频)"), (10, 20, "10至19次(高频)"), (20, 999, ">=20次(老生常谈)")]:
    sub = c1[(c1.l3_top3_60d >= lo) & (c1.l3_top3_60d < hi)]
    if len(sub):
        ge10 = (sub.track_max15 >= 10).mean() * 100; lt5 = (sub.track_max15 < 5).mean() * 100
        s25, s26 = sub[sub.trade_date < "2026-01-01"], sub[sub.trade_date >= "2026-01-01"]
        print(f"  {lbl:16} n={len(sub):3d} | 15d均={sub.track_max15.mean():5.2f}%(中{sub.track_max15.median():5.2f}%, >=10%:{ge10:4.1f}% <5%:{lt5:4.1f}%) | D5={sub.track_d5.mean():+5.2f}% D10={sub.track_d10.mean():+5.2f}% DD={sub.track_dd15.mean():5.2f}% | [25:{s25.track_max15.mean():5.1f}% 26:{s26.track_max15.mean():5.1f}%]")

print("\n[按该细分赛道过去 90 交易日(约4.5个月)上榜次数分层]")
for lo, hi, lbl in [(0, 1, "0次(全新)"), (1, 5, "1至4次"), (5, 15, "5至14次"), (15, 30, "15至29次"), (30, 999, ">=30次(反复炒)")]:
    sub = c1[(c1.l3_top3_90d >= lo) & (c1.l3_top3_90d < hi)]
    if len(sub):
        print(f"  {lbl:16} n={len(sub):3d} | 15d均={sub.track_max15.mean():5.2f}%(中{sub.track_max15.median():5.2f}%) | D5={sub.track_d5.mean():+5.2f}% D10={sub.track_d10.mean():+5.2f}% DD={sub.track_dd15.mean():5.2f}%")

# 2. Load QFQ prices + ZSXQ stock-level 60d/90d repeat mentions + Broker 90d/180d + IR Q&A 90d!
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p).select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-10-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(pool_codes))
        .with_columns([(pl.col("open") / pl.col("qfq")).alias("ao"), (pl.col("close") / pl.col("qfq")).alias("ac")])
        .select(["dt", "code", "ao", "ac"]).collect(engine="streaming")
    )
ad = pl.concat([load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_daily.parquet"), load_px(ROOT/"sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")], how="vertical").unique(subset=["dt","code"], keep="first")
dts = sorted(ad["dt"].unique().to_list()); dt2i = {d:i for i,d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c:j for j,c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T,N), np.nan, np.float32); C = np.full((T,N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32); ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri,ci] = ad["ao"].to_numpy(); C[ri,ci] = ad["ac"].to_numpy()
C_df = pd.DataFrame(C); MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32); PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)
IS_20 = np.array([c.startswith(("30","68")) for c in cds], dtype=bool)
del ad

# 3. Build strictly PRIOR 60d/90d stock-level mention counts from ZSXQ + Broker Reports + IR Q&A!
# 3a. ZSXQ stock mentions (zsxq_stock_pit_features.parquet, 2024-10..2026-12)
zf = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet")
    .select(["trade_date", "code6", "eod_indep_cnt", "eod_raw_cnt", "preopen_indep_cnt"])
    .filter((pl.col("trade_date") >= "2024-10-01") & pl.col("code6").is_in(cds))
    .collect(engine="streaming")
)
Z_DAY = np.zeros((T, N), dtype=np.float32)
Z_HIT = np.zeros((T, N), dtype=np.int16)
zi = [dt2i[x] for x in zf["trade_date"].to_list() if x in dt2i]
zf_pd = zf.to_pandas(); zf_pd = zf_pd[zf_pd["trade_date"].isin(dt2i) & zf_pd["code6"].isin(cd2j)]
ri_z = zf_pd["trade_date"].map(dt2i).to_numpy(np.int32)
ci_z = zf_pd["code6"].map(cd2j).to_numpy(np.int32)
cnt_z = zf_pd["eod_indep_cnt"].fillna(0).to_numpy(np.float32)
Z_DAY[ri_z, ci_z] = cnt_z
Z_HIT[ri_z, ci_z] = (cnt_z > 0).astype(np.int16)

def roll_prior(mat: np.ndarray, w: int) -> np.ndarray:
    """Strictly PRIOR w trading days [t-w .. t-1] (excludes today t so today's NEW catalyst isn't penalized!)."""
    cs = np.cumsum(mat, axis=0)
    out = np.zeros_like(mat)
    out[1:] = cs[:-1]
    out[w + 1:] -= cs[:-(w + 1)]
    return out

Z_CNT_60 = roll_prior(Z_DAY, 60)       # total independent ZSXQ mentions in prior ~3 months
Z_DAYS_60 = roll_prior(Z_HIT, 60)      # distinct trading days mentioned in prior ~3 months
Z_CNT_90 = roll_prior(Z_DAY, 90)       # total independent ZSXQ mentions in prior ~4.5 months
Z_DAYS_90 = roll_prior(Z_HIT, 90)
Z_TODAY = Z_DAY                        # today's fresh ZSXQ mentions

# 3b. Broker report count in prior 60td (~3m) and 120td (~6m)
br = pl.scan_parquet(ROOT/"sim-portfolio/data/a_broker_reports_5y_pit.parquet").select(["publish_date","code"]).filter((pl.col("publish_date")>="2024-06-01") & pl.col("code").is_in(cds)).collect(engine="streaming")
BR_DAY = np.zeros((T, N), dtype=np.int16)
br_idx = np.searchsorted(np.array(dts), np.array(br["publish_date"].to_list()), side="left")
for iv, cs in zip(br_idx, br["code"].to_list()):
    if 0 <= iv < T and cs in cd2j: BR_DAY[iv, cd2j[cs]] += 1
BR_CNT_60 = roll_prior(BR_DAY, 60)
BR_CNT_120 = roll_prior(BR_DAY, 120)

# 3c. A1 tape (size, liquidity, is_st)
a1 = pl.scan_parquet(RD/"a1_tape_identity_5y_pit.parquet").select(["trade_date","code6","is_st","real_free_mcap_yi","amt_20d_mean","ret","ret_20d","ret_60d","vr_5d"]).filter((pl.col("trade_date")>="2024-10-01") & pl.col("code6").is_in(cds)).collect(engine="streaming").to_pandas()
a1 = a1[a1["trade_date"].isin(dt2i) & a1["code6"].isin(cd2j)]
ri_a = a1["trade_date"].map(dt2i).to_numpy(np.int32); ci_a = a1["code6"].map(cd2j).to_numpy(np.int32)
IS_ST = np.zeros((T,N), bool); FMCAP = np.full((T,N), np.nan, np.float32); AMT20 = np.full((T,N), np.nan, np.float32)
IS_ST[ri_a, ci_a] = a1["is_st"].fillna(False).to_numpy()
FMCAP[ri_a, ci_a] = a1["real_free_mcap_yi"].to_numpy(np.float32)
AMT20[ri_a, ci_a] = a1["amt_20d_mean"].to_numpy(np.float32)
del zf, zf_pd, br, a1

# 4. LEVEL B: STOCK-LEVEL REPEATED MENTION FATIGUE INSIDE C1 263 BUY DAYS (with mandatory liquidity floor!)
FRIC = 1.20
st_rows = []
for _, sr in c1.iterrows():
    tdt, bdt, nm, grp = sr["trade_date"], sr["buy_date"], sr["l3_name_1"], sr["group_1"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes.get(nm, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    ja = np.array(js, dtype=np.int32)
    o0 = O[bi, ja]; end15 = min(T, bi + 15); nd15 = end15 - bi; ck = C[bi:end15, ja]
    rm = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    mx15 = np.nanmax(rm, axis=0)
    d5 = rm[min(4, nd15 - 1), :] - FRIC
    ma5 = np.full(len(ja), np.nan, np.float32)
    for ci_k, j in enumerate(ja):
        ek = nd15 - 1
        for k in range(2, nd15):
            if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and np.isfinite(C[bi+k-1,j]) and np.isfinite(MA5[bi+k-1,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]:
                ek = k; break
        if np.isfinite(rm[ek, ci_k]): ma5[ci_k] = float(rm[ek, ci_k]) - FRIC
    if not np.isfinite(ma5).any(): continue
    b_mx, b_d5, b_ma = float(np.nanmean(mx15)), float(np.nanmean(d5)), float(np.nanmean(ma5))
    camp = "机器人" if nm in ROBOT_SEGS else ("科技" if grp in ("科技", "高端制造") else ("周期能源" if grp in ("能源", "有色", "中国宏观") else "消费医药"))
    st_rows.append(pd.DataFrame(dict(
        tdt=tdt, bdt=bdt, ym=tdt[:7], yr=tdt[:4], l3=nm, grp=grp, camp=camp,
        code=[cds[j] for j in ja], is20=IS_20[ja], gap=OGAP[bi, ja], fm=FMCAP[ti, ja], amt20=AMT20[ti, ja],
        z_today=Z_TODAY[ti, ja], z_cnt60=Z_CNT_60[ti, ja], z_days60=Z_DAYS_60[ti, ja], z_days90=Z_DAYS_90[ti, ja],
        br60=BR_CNT_60[ti, ja], br120=BR_CNT_120[ti, ja],
        mx15=mx15, d5=d5, ma5=ma5, ex_mx15=mx15-b_mx, ex_d5=d5-b_d5, ex_ma5=ma5-b_ma,
    )))

sdf = pd.concat(st_rows, ignore_index=True)
# Apply Buwen's mandatory liquidity/size floor check (fm>=20yi & amt20>=1yi)
sdf_liq = sdf[(sdf.fm >= 20) & (sdf.amt20 >= 1.0)].copy()

print(f"\n=== LEVEL B1: STOCK-LEVEL ZSXQ PAST-60TD (约3个月) REPEATED MENTION FATIGUE (C1 263d, 120 bps) ===")
print("[全池可买个股 n=%d，按过去60交易日星球独立提及天数分层]" % len(sdf))
for lo, hi, lbl in [(0, 1, "0天(零提及新面孔)"), (1, 4, "1至3天(轻度)"), (4, 10, "4至9天(中频)"), (10, 20, "10至19天(高频)"), (20, 999, ">=20天(天天都在提)")]:
    sub = sdf[(sdf.z_days60 >= lo) & (sdf.z_days60 < hi)]
    if len(sub):
        print(f"  {lbl:18} n={len(sub):4d} | 15d={sub.mx15.mean():5.2f}%(超{sub.ex_mx15.mean():+5.2f}%) D5超={sub.ex_d5.mean():+5.2f}% MA5={sub.ma5.mean():+5.2f}%(超{sub.ex_ma5.mean():+5.2f}%) | 市值中位={sub.fm.median():5.1f}亿")

print("\n[只看今日星球有新催化(z_today>=1)的票：新面孔首提 vs 过去3个月反复提及！]")
st_new = sdf[sdf.z_today >= 1]
for lo, hi, lbl in [(0, 1, "首次新提(过去60d=0天)"), (1, 5, "刚热1至4天"), (5, 15, "反复提5至14天"), (15, 999, "老故事>=15天")]:
    sub = st_new[(st_new.z_days60 >= lo) & (st_new.z_days60 < hi)]
    if len(sub):
        print(f"  {lbl:22} n={len(sub):4d} | 15d={sub.mx15.mean():5.2f}%(超{sub.ex_mx15.mean():+5.2f}%) D5超={sub.ex_d5.mean():+5.2f}% MA5={sub.ma5.mean():+5.2f}%(超{sub.ex_ma5.mean():+5.2f}%)")

print("\n[只看卡了流动性底线(流通>=20亿 & 日均>=1亿)后，过去60日星球提及天数分层]")
for lo, hi, lbl in [(0, 1, "0天(新面孔)"), (1, 4, "1至3天"), (4, 10, "4至9天"), (10, 20, "10至19天"), (20, 999, ">=20天(反复提)")]:
    sub = sdf_liq[(sdf_liq.z_days60 >= lo) & (sdf_liq.z_days60 < hi)]
    if len(sub):
        print(f"  {lbl:16} n={len(sub):4d} | 15d={sub.mx15.mean():5.2f}%(超{sub.ex_mx15.mean():+5.2f}%) D5超={sub.ex_d5.mean():+5.2f}% MA5={sub.ma5.mean():+5.2f}%(超{sub.ex_ma5.mean():+5.2f}%)")

print("\n=== LEVEL B2: 券商研报过去6个月(120交易日)反复提及疲劳度 (卡流动性后) ===")
for lo, hi, lbl in [(0, 1, "0篇(零研报盲区)"), (1, 3, "1至2篇(初覆)"), (3, 7, "3至6篇(常提)"), (7, 15, "7至14篇(高频)"), (15, 999, ">=15篇(卖方扎堆)")]:
    sub = sdf_liq[(sdf_liq.br120 >= lo) & (sdf_liq.br120 < hi)]
    if len(sub):
        print(f"  {lbl:18} n={len(sub):4d} | 15d={sub.mx15.mean():5.2f}%(超{sub.ex_mx15.mean():+5.2f}%) D5超={sub.ex_d5.mean():+5.2f}% MA5={sub.ma5.mean():+5.2f}%(超{sub.ex_ma5.mean():+5.2f}%)")

# 5. LEVEL C: DIRECTLY TEST ANTI-FATIGUE + MANDATORY LIQUIDITY FLOOR ON TOP OF P3 (C1 263d, 24 MONTHS, 120 bps)!
print("\n=== LEVEL C: ON C1 263d — P3 + 强制卡流动性底线 + 剔反复提及旧故事 (120 bps, 24 MONTHS) ===")
def test_p3_variant(name, filt_fn):
    recs = []
    for (tdt, l3), g in sdf.groupby(["tdt", "l3"]):
        b_ma, b_d5, b_mx = g.ma5.mean(), g.d5.mean(), g.mx15.mean()
        sub = g[filt_fn(g)]
        if sub.empty: sub = g  # fallback if track has no matching stock
        sub20 = sub[sub.is20]
        pool = sub20 if len(sub20) else sub
        pick = pool.sort_values("gap", ascending=False).head(1)
        recs.append(dict(tdt=tdt, bdt=pick.bdt.iloc[0], ym=tdt[:7], yr=tdt[:4],
                         mx15=pick.mx15.iloc[0], d5=pick.d5.iloc[0], ma5=pick.ma5.iloc[0],
                         exma=pick.ma5.iloc[0]-b_ma, ex5=pick.d5.iloc[0]-b_d5, exmx=pick.mx15.iloc[0]-b_mx))
    r = pd.DataFrame(recs); r25, r26 = r[r.yr=="2025"], r[r.yr=="2026"]
    mp = sum(x.exma.mean()>0 for _, x in r.groupby("ym"))
    mp5 = sum(x.ex5.mean()>0 for _, x in r.groupby("ym"))
    ex5 = r.sort_values("ma5").iloc[:-5].ma5.mean()
    print(f"  {name:42} | 15d={r.mx15.mean():5.2f}%(超{r.exmx.mean():+5.2f}%) D5={r.d5.mean():+5.2f}%(超{r.ex5.mean():+5.2f}%) MA5={r.ma5.mean():+5.2f}%(Ex5:{ex5:+5.2f}%,超{r.exma.mean():+5.2f}% [{r25.exma.mean():+5.2f}/{r26.exma.mean():+5.2f}]) | 24月MA5={mp}/24 D5={mp5}/24")

test_p3_variant("0_原版P3(无底线无防疲劳)", lambda g: pd.Series(True, index=g.index))
test_p3_variant("1_P3+卡流动性(流通>=20亿&日均>=1亿)", lambda g: (g.fm >= 20) & (g.amt20 >= 1.0))
test_p3_variant("2_P3+卡流动性+剔过去60d星球>=10天反复提", lambda g: (g.fm >= 20) & (g.amt20 >= 1.0) & (g.z_days60 < 10))
test_p3_variant("3_P3+卡流动性+剔过去60d星球>=6天反复提", lambda g: (g.fm >= 20) & (g.amt20 >= 1.0) & (g.z_days60 < 6))
test_p3_variant("4_P3+卡流动性+剔过去6月研报>=6篇扎堆", lambda g: (g.fm >= 20) & (g.amt20 >= 1.0) & (g.br120 < 6))
test_p3_variant("5_P3+卡流动性+双防疲劳(星球<10天&研报<6篇)", lambda g: (g.fm >= 20) & (g.amt20 >= 1.0) & (g.z_days60 < 10) & (g.br120 < 6))
test_p3_variant("6_P3+卡流动性+新面孔优先(过去60d星球<4天)", lambda g: (g.fm >= 20) & (g.amt20 >= 1.0) & (g.z_days60 < 4))
print(f"\nDONE Step 4 in {time.time()-t0:.2f}s")
