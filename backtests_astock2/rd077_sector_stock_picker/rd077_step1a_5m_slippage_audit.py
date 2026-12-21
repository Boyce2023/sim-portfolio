#!/opt/homebrew/bin/python3.13
"""RD077 Step 1A: Real 09:25 -> 09:30/09:35 5-minute K-line execution slippage & liquidity audit."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd077_sector_stock_picker"
OUT.mkdir(parents=True, exist_ok=True)
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

# Load C1 263d W5 picks (P3 + 3WAY_D + Track EW) from w5_combo / reconstruct exact picks cleanly
raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}
pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1 = ssot[ssot["c1_buy"] == True].copy().reset_index(drop=True)

# Load QFQ + raw daily open/close for exact 5m alignment check
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p)
        .select(["ticker", "date", "open", "high", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
              .then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(pool_codes))
        .with_columns([
            (pl.col("open") / pl.col("qfq")).alias("ao"),
            (pl.col("close") / pl.col("qfq")).alias("ac"),
        ])
        .select(["dt", "code", "open", "close", "ao", "ac", "qfq"])
        .collect(engine="streaming")
    )
ad = pl.concat([
    load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"),
    load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"),
], how="vertical").unique(subset=["dt", "code"], keep="first")

dts = sorted(ad["dt"].unique().to_list()); dt2i = {d: i for i, d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c: j for j, c in enumerate(cds)}
O = np.full((len(dts), len(cds)), np.nan, np.float32)
C = np.full((len(dts), len(cds)), np.nan, np.float32)
RO = np.full((len(dts), len(cds)), np.nan, np.float32)
Q = np.full((len(dts), len(cds)), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32)
ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri, ci] = ad["ao"].to_numpy(); C[ri, ci] = ad["ac"].to_numpy()
RO[ri, ci] = ad["open"].to_numpy(); Q[ri, ci] = ad["qfq"].to_numpy()
del ad

C_df = pd.DataFrame(C)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim_arr = np.array([0.195 if c.startswith(("30", "68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O)) | (O <= 0) | (~np.isfinite(PC)) | (PC <= 0) | ((O / PC - 1.0) >= (lim_arr[None, :] - 0.003))
ogap = np.where((O > 0) & (PC > 0), (O / PC - 1.0) * 100.0, np.nan)
is20 = np.array([c.startswith(("30", "68")) for c in cds], dtype=bool)
is_st = np.zeros((len(dts), len(cds)), dtype=bool)
st_df = pl.scan_parquet(RD / "a1_tape_identity_5y_pit.parquet").select(["trade_date", "code6", "is_st", "amt_20d_mean"]).filter((pl.col("trade_date") >= "2024-12-01") & pl.col("code6").is_in(cds)).collect(engine="streaming")
AMT20 = np.full((len(dts), len(cds)), np.nan, np.float32)
si = np.array([dt2i[x] for x in st_df["trade_date"].to_list() if x in dt2i], np.int32)
# Safe aligned index
st_pd = st_df.to_pandas()
st_pd = st_pd[st_pd["trade_date"].isin(dt2i) & st_pd["code6"].isin(cd2j)]
ri2 = st_pd["trade_date"].map(dt2i).to_numpy(np.int32)
ci2 = st_pd["code6"].map(cd2j).to_numpy(np.int32)
is_st[ri2, ci2] = st_pd["is_st"].fillna(False).to_numpy()
AMT20[ri2, ci2] = st_pd["amt_20d_mean"].to_numpy(np.float32)
del st_df, st_pd

# Collect needed (buy_date, code) pairs across P3 variants + Track EW sample
picks_rows = []
for _, sr in c1.iterrows():
    tdt, bdt, nm, grp = sr["trade_date"], sr["buy_date"], sr["l3_name_1"], sr["group_1"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes.get(nm, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not is_st[ti, cd2j[c]])]
    if not js: continue
    ja = np.array(js, dtype=np.int32)
    m20 = is20[ja]; pool = ja[m20] if m20.any() else ja
    gaps = ogap[bi, pool]
    # Variant 1: P3 pure (uncapped)
    j_p3 = int(pool[int(np.nanargmax(gaps))])
    # Variant 2: P3 capped <= 8%
    m_c8 = np.isfinite(gaps) & (gaps <= 8.0)
    j_c8 = int(pool[m_c8][int(np.nanargmax(gaps[m_c8]))]) if m_c8.any() else j_p3
    # Variant 3: P3 capped <= 6%
    m_c6 = np.isfinite(gaps) & (gaps <= 6.0)
    j_c6 = int(pool[m_c6][int(np.nanargmax(gaps[m_c6]))]) if m_c6.any() else j_c8
    # Variant 4: P3 + amt20 >= 1.5亿
    a20 = AMT20[ti, pool]
    m_liq = np.isfinite(gaps) & (a20 >= 1.5)
    j_liq = int(pool[m_liq][int(np.nanargmax(gaps[m_liq]))]) if m_liq.any() else j_p3
    for tag, jv in [("P3_纯20cm竞价Top1", j_p3), ("P3_竞价<=8%封顶", j_c8), ("P3_竞价<=6%封顶", j_c6), ("P3_日均成交>=1.5亿", j_liq)]:
        picks_rows.append(dict(tag=tag, tdt=tdt, bdt=bdt, bi=bi, ti=ti, l3=nm, grp=grp, j=jv, code=cds[jv], auc_gap=float(ogap[bi, jv]), amt20=float(AMT20[ti, jv])))
pdf = pd.DataFrame(picks_rows)
need_codes = sorted(pdf["code"].unique().tolist())
need_dts = sorted(pdf["bdt"].unique().tolist())

# Load hhmm_int == 935 bars from BOTH cn_5m_2y_warehouse/shards + all_strategies_5m_complete_pit.parquet
wh = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
frames = []
for c in need_codes:
    fp = wh / f"{c}.parquet"
    if fp.exists():
        f = pl.scan_parquet(fp).filter((pl.col("hhmm_int") == 935) & pl.col("date").is_in(need_dts)).select(["c6", "date", "open", "high", "low", "close", "volume", "amount"]).collect()
        if len(f): frames.append(f)

f_all = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/all_strategies_5m_complete_pit.parquet")
    .filter((pl.col("hhmm_int") == 935) & pl.col("c6").is_in(need_codes) & pl.col("date").is_in(need_dts))
    .select(["c6", "date", "open", "high", "low", "close", "volume", "amount"])
    .with_columns([
        pl.col("open").cast(pl.Float32), pl.col("high").cast(pl.Float32),
        pl.col("low").cast(pl.Float32), pl.col("close").cast(pl.Float32),
        pl.col("volume").cast(pl.Float64), pl.col("amount").cast(pl.Float64),
    ])
    .collect(engine="streaming")
)
if len(f_all): frames.append(f_all)
b935 = pl.concat(frames, how="vertical").unique(subset=["c6", "date"], keep="first").to_pandas() if frames else pd.DataFrame()
b935_map = {(r.c6, r.date): r for r in b935.itertuples(index=False)} if len(b935) else {}
print(f"Loaded {len(b935)} unique (code, date) 09:35 5m bars for {len(need_codes)} picked codes in {time.time()-t0:.2f}s")

# Evaluate exact real-world slippage and post-slippage returns (at 120 bps round-trip!)
FRIC = 1.20
out_rows = []
for r in pdf.itertuples(index=False):
    bi, j = r.bi, r.j
    o_adj = float(O[bi, j]); o_raw = float(RO[bi, j]); q0 = float(Q[bi, j])
    end = min(len(dts), bi + 15); nd = end - bi
    ck = C[bi:end, j]
    # Find MA5 exit day and D5 close (both QFQ-adjusted)
    ek = nd - 1
    for k in range(2, nd):
        cc, mm, cp, mp = C[bi+k, j], MA5[bi+k, j], C[bi+k-1, j], MA5[bi+k-1, j]
        if np.isfinite(cc) and np.isfinite(mm) and np.isfinite(cp) and np.isfinite(mp) and (cc < mm) and (cp < mp):
            ek = k; break
    c_ma5 = float(ck[ek])
    c_d5 = float(ck[min(4, nd - 1)])
    bar = b935_map.get((r.code, r.bdt))
    has_5m = bar is not None and bar.open > 0 and bar.close > 0
    if has_5m:
        # Check whether 5m open matches raw daily open or adj open (same-day ratio cancels qfq 100%!)
        err_raw = abs(bar.open - o_raw) / o_raw if o_raw > 0 else 9.9
        err_adj = abs(bar.open - o_adj) / o_adj if o_adj > 0 else 9.9
        vwap = (bar.amount / bar.volume) if (bar.volume > 0 and bar.amount > 0) else (bar.open + bar.high + bar.low + bar.close) / 4.0
        # Guard if amount is in wan or shares in lots -> check ratio against bar.open
        if not (0.75 * bar.open <= vwap <= 1.25 * bar.open):
            vwap = (bar.open + bar.high + bar.low + bar.close) / 4.0
        mid_hi = 0.5 * (vwap + bar.high)
        slip_vwap = (vwap / bar.open - 1.0) * 100.0
        slip_c935 = (bar.close / bar.open - 1.0) * 100.0
        slip_hi = (mid_hi / bar.open - 1.0) * 100.0
        # Did stock lock limit-up during first 5 minutes?
        lim_p = lim_arr[j]
        pc_raw = float(PC[bi, j]) * q0
        hit_zt_5m = bool((bar.high / pc_raw - 1.0) >= (lim_p - 0.002)) if pc_raw > 0 else False
        amt_5m_wan = float(bar.amount) / 1e4
        # Exact entry adjusted prices via same-day scaling ratio
        ent_open = o_adj
        ent_vwap = o_adj * (vwap / bar.open)
        ent_c935 = o_adj * (bar.close / bar.open)
        ent_midhi = o_adj * (mid_hi / bar.open)
    else:
        err_raw = err_adj = slip_vwap = slip_c935 = slip_hi = amt_5m_wan = np.nan
        hit_zt_5m = False
        ent_open = o_adj; ent_vwap = ent_c935 = ent_midhi = np.nan

    def ret_net(c_exit, ent):
        return (c_exit / ent - 1.0) * 100.0 - FRIC if (np.isfinite(c_exit) and np.isfinite(ent) and ent > 0) else np.nan

    out_rows.append(dict(
        tag=r.tag, tdt=r.tdt, bdt=r.bdt, l3=r.l3, grp=r.grp, code=r.code, auc_gap=r.auc_gap, amt20=r.amt20,
        has_5m=has_5m, err_raw=err_raw, err_adj=err_adj, amt_5m_wan=amt_5m_wan, hit_zt_5m=hit_zt_5m,
        slip_vwap=slip_vwap, slip_c935=slip_c935, slip_hi=slip_hi,
        ma5_open=ret_net(c_ma5, ent_open), ma5_vwap=ret_net(c_ma5, ent_vwap),
        ma5_c935=ret_net(c_ma5, ent_c935), ma5_midhi=ret_net(c_ma5, ent_midhi),
        d5_open=ret_net(c_d5, ent_open), d5_vwap=ret_net(c_d5, ent_vwap), d5_c935=ret_net(c_d5, ent_c935),
    ))

odf = pd.DataFrame(out_rows)
odf.to_parquet(OUT / "rd077_5m_slippage_audit.parquet", index=False)

print("\n=== RD077 STEP 1A: REAL 5M 09:25 -> 09:30/09:35 SLIPPAGE AUDIT (120 bps ROUND-TRIP) ===")
m_all = odf[odf.has_5m]
print(f"5m open alignment check: median |5m_open - raw_daily_open|/open = {m_all.err_raw.median()*100:.4f}% | vs adj_open = {m_all.err_adj.median()*100:.4f}%")
for tag, g in odf.groupby("tag", sort=False):
    m = g[g.has_5m]
    print(f"\n[{tag}] total={len(g)} | 5m matched={len(m)} ({len(m)/len(g)*100:.1f}%) | 5m首bar触涨停={m.hit_zt_5m.mean()*100:.1f}% | 5m首bar成交额中位={m.amt_5m_wan.median():.0f}万 (P10={m.amt_5m_wan.quantile(0.1):.0f}万)")
    print(f"  09:25->09:30-35 真实滑点(正=买贵了): VWAP均={m.slip_vwap.mean():+.2f}%(中{m.slip_vwap.median():+.2f}%, P90={m.slip_vwap.quantile(0.9):+.2f}%) | 09:35收均={m.slip_c935.mean():+.2f}%(中{m.slip_c935.median():+.2f}%) | 恶劣MidHi均={m.slip_hi.mean():+.2f}%")
    print(f"  匹配5m样本真实120bps净收益 MA5: 理想0925开={m.ma5_open.mean():+.2f}% | 真实VWAP={m.ma5_vwap.mean():+.2f}% | 保守0935收={m.ma5_c935.mean():+.2f}% | 恶劣MidHi={m.ma5_midhi.mean():+.2f}%")
    print(f"  匹配5m样本真实120bps净收益 D5 : 理想0925开={m.d5_open.mean():+.2f}% | 真实VWAP={m.d5_vwap.mean():+.2f}% | 保守0935收={m.d5_c935.mean():+.2f}%")
    # Breakdown by auc_gap buckets (<3%, 3-6%, 6-10%, >10%)
    if tag == "P3_纯20cm竞价Top1":
        print("  按竞价高开幅度拆解滑点与真实VWAP MA5净收益:")
        for lo, hi, lbl in [(-99, 2, "<2%"), (2, 5, "2至5%"), (5, 8, "5至8%"), (8, 12, "8至12%"), (12, 99, ">=12%")]:
            sub = m[(m.auc_gap >= lo) & (m.auc_gap < hi)]
            if len(sub):
                print(f"    竞价 {lbl:6} (n={len(sub):3d}): VWAP滑点={sub.slip_vwap.mean():+.2f}% 0935收滑点={sub.slip_c935.mean():+.2f}% 5m触板={sub.hit_zt_5m.mean()*100:4.1f}% | 理想MA5={sub.ma5_open.mean():+6.2f}% -> 真实VWAP={sub.ma5_vwap.mean():+6.2f}% / 0935收={sub.ma5_c935.mean():+6.2f}%")
print(f"\nDONE Step 1A in {time.time()-t0:.2f}s")
