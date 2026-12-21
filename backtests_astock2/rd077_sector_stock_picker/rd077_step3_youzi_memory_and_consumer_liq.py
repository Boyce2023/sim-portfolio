#!/opt/homebrew/bin/python3.13
"""RD077 Step 3: Strictly PIT Youzi Catalyst Memory (PURE_SINGLE_THEME vs MULTI_THEME_YOUZI_SHELL via join_asof)
+ Consumer Liquidity/Size Floor Ablation (fixing 10-15yi micro-cap zombie flaw while verifying 6Y Train/OOS)."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd077_sector_stock_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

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

# 1. Load 6Y QFQ prices (incl. delisted)
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p).select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2020-11-01")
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
del ad
C_df = pd.DataFrame(C); MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32); PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim = np.array([0.195 if c.startswith(("30","68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O))|(O<=0)|(~np.isfinite(PC))|(PC<=0)|((O/PC-1.0)>=(lim[None,:]-0.003))
OGAP = np.where((O>0)&(PC>0), (O/PC-1.0)*100.0, np.nan)

# 2. Load strictly PIT Youzi Catalyst Memory via backward asof onto trading calendar (zero leak, zero W4 drop bug!)
ym_ev = (
    pl.read_parquet(
        ROOT / "sim-portfolio/data/mainline_master/stock_youzi_catalyst_memory_5y_pit.parquet",
        columns=["trade_date", "code6", "zt_cnt_2y", "theme_concentration_hhi", "is_multi_theme_switcher", "distinct_plate_cnt_2y"],
    )
    .filter(pl.col("code6").is_in(cds))
    .with_columns(pl.col("trade_date").str.strptime(pl.Date, "%Y-%m-%d").alias("ev_dt"))
    .unique(subset=["code6", "ev_dt"], keep="last")
    .sort(["code6", "ev_dt"])
)
# Build T x N backward-filled arrays strictly within 2-year validity (<= 730 calendar days from last zt!)
dt_dates = np.array([np.datetime64(d, "D") for d in dts])
HHI = np.full((T, N), np.nan, np.float32)
MULTI = np.zeros((T, N), dtype=np.int8)   # 1 = MULTI_THEME_YOUZI_SHELL
PURE = np.zeros((T, N), dtype=np.int8)    # 1 = PURE_SINGLE_THEME (zt_cnt_2y>=2, hhi>=0.50, not multi)
ZTC2Y = np.zeros((T, N), dtype=np.int16)

for c6, g in ym_ev.group_by("code6"):
    c_str = c6[0] if isinstance(c6, tuple) else c6
    if c_str not in cd2j: continue
    j = cd2j[c_str]
    ev_d = g["ev_dt"].to_numpy().astype("datetime64[D]")
    zt2 = g["zt_cnt_2y"].to_numpy()
    hhi = g["theme_concentration_hhi"].to_numpy()
    msw = g["is_multi_theme_switcher"].to_numpy()
    # searchsorted(side="right") - 1 gives strictly latest event <= trade_date (100% PIT!)
    pos = np.searchsorted(ev_d, dt_dates, side="right") - 1
    valid = pos >= 0
    if not valid.any(): continue
    age = (dt_dates[valid] - ev_d[pos[valid]]).astype(np.int64)
    fresh = age <= 730
    idx_t = np.where(valid)[0][fresh]
    p_f = pos[valid][fresh]
    HHI[idx_t, j] = hhi[p_f]
    ZTC2Y[idx_t, j] = zt2[p_f]
    MULTI[idx_t, j] = msw[p_f].astype(np.int8)
    PURE[idx_t, j] = ((zt2[p_f] >= 2) & (hhi[p_f] >= 0.50) & (~msw[p_f])).astype(np.int8)
del ym_ev

# 3. Load A1 tape + events + 180d zero-broker
a1 = pl.scan_parquet(RD/"a1_tape_identity_5y_pit.parquet").select(["trade_date","code6","is_st","ret","vr_5d","ret_20d","real_free_mcap_yi","amt_20d_mean","zt_cnt_20d"]).filter(pl.col("code6").is_in(cds)&pl.col("trade_date").is_in(dts)).collect(engine="streaming")
ai = np.array([dt2i[x] for x in a1["trade_date"].to_list()], np.int32); aj = np.array([cd2j[x] for x in a1["code6"].to_list()], np.int32)
def mk(col, fill=np.nan, dt=np.float32):
    m = np.full((T,N), fill, dtype=dt)
    m[ai,aj] = a1[col].fill_null(fill).to_numpy() if fill is not np.nan else a1[col].to_numpy()
    return m
IS_ST=mk("is_st",False,bool); RET=mk("ret"); RET20=mk("ret_20d"); FMCAP=mk("real_free_mcap_yi"); AMT20=mk("amt_20d_mean"); ZT20=mk("zt_cnt_20d",0.0)
nm_df = pl.scan_parquet(ROOT/"sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet").select(["code6","name"]).filter(pl.col("code6").is_in(cds)).unique(subset=["code6"], keep="last").collect(engine="streaming")
cd2nm = dict(zip(nm_df["code6"].to_list(), nm_df["name"].to_list()))
del a1, nm_df

ev = pl.concat([pl.read_parquet(RD/"research_event_archetypes_5y_pit.parquet", columns=["trade_date","code6","sub_type"]), pl.read_parquet(RD/"research_r1_addons_5y_pit.parquet", columns=["trade_date","code6","sub_type"])], how="vertical").with_columns(pl.col("trade_date").cast(pl.String).str.slice(0,10).alias("dt")).filter(pl.col("code6").is_in(cds)&pl.col("dt").is_in(dts))
def build_roll(subs, w):
    m = np.zeros((T,N), dtype=np.int16)
    sub_df = ev.filter(pl.col("sub_type").is_in(list(subs)))
    for d_s, c_s in zip(sub_df["dt"].to_list(), sub_df["code6"].to_list()): m[dt2i[d_s], cd2j[c_s]] += 1
    cs = np.cumsum(m, axis=0); out = cs.copy(); out[w:] -= cs[:-w]
    return (out > 0).astype(np.int8)
EV_INF = build_roll({"E1c_STMT_DECL_INFLECT","E1a_PREANN_TURN","E1d_PREANN_DEDUCT_TURN","E1d_STMT_DEDUCT_TURN"}, 60)
EV_WASH = build_roll({"E_NEG_PREANN_SEVERE"}, 65)
EV_MILD = build_roll({"E_NEG_PREANN_MILD","E2e_PARENT_FAKE_BEAT"}, 65)
EV_INC = build_roll({"E6b_INCENTIVE"}, 65)
br = pl.scan_parquet(ROOT/"sim-portfolio/data/a_broker_reports_5y_pit.parquet").select(["publish_date","code"]).filter(pl.col("code").is_in(cds)).with_columns(pl.col("publish_date").cast(pl.String).str.slice(0,10).alias("dt")).collect(engine="streaming")
br_imp = np.zeros((T,N), dtype=np.int16)
br_idx = np.searchsorted(np.array(dts), np.array(br["dt"].to_list()), side="left")
for iv, cs in zip(br_idx, br["code"].to_list()):
    if 0 <= iv < T and cs in cd2j: br_imp[iv, cd2j[cs]] += 1
cs_b = np.cumsum(br_imp, axis=0); b120 = cs_b.copy(); b120[120:] -= cs_b[:-120]
ZBR180 = np.zeros((T,N), dtype=np.int8); ZBR180[1:,:] = (b120[:-1,:] == 0).astype(np.int8); ZBR180[:120,:] = 0
del ev, br, br_imp
print(f"Loaded all 6Y PIT Youzi Memory + Events in {time.time()-t0:.2f}s")

FRIC = 1.20
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
ws = ws[ws["is_wave_start"] == True].copy()

def camp_of(seg, grp):
    if seg in ROBOT_SEGS: return "机器人"
    if grp in ("科技", "高端制造"): return "科技与其他制造"
    if grp in ("能源", "有色", "中国宏观"): return "周期能源"
    if grp == "消费": return "大消费"
    return "医疗"

# --- PART 1: PURE_SINGLE_THEME vs MULTI_THEME_YOUZI_SHELL vs NO_ZT_2Y across all 5 camps ---
rows = []
for _, sr in ws.iterrows():
    tdt, bdt, nm, grp = sr["trade_date"], sr["buy_date"], sr["l3_name"], sr["group"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes.get(nm, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    ja = np.array(js, dtype=np.int32)
    o0 = O[bi, ja]; end20 = min(T, bi + 20); nd20 = end20 - bi; ck = C[bi:end20, ja]
    rm = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    d5 = rm[min(4, nd20 - 1), :] - FRIC; d20 = rm[nd20 - 1, :] - FRIC
    nd15 = min(T, bi + 15) - bi; ma5 = np.full(len(ja), np.nan, np.float32)
    for ci_k, j in enumerate(ja):
        ek = nd15 - 1
        for k in range(2, nd15):
            if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and np.isfinite(C[bi+k-1,j]) and np.isfinite(MA5[bi+k-1,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]:
                ek = k; break
        if np.isfinite(rm[ek, ci_k]): ma5[ci_k] = float(rm[ek, ci_k]) - FRIC
    if not (np.isfinite(d5).any() and np.isfinite(d20).any() and np.isfinite(ma5).any()): continue
    ex5, ex20, exma = d5 - np.nanmean(d5), d20 - np.nanmean(d20), ma5 - np.nanmean(ma5)
    sp = "TR_21_24" if tdt <= "2024-12-31" else "OOS_25_26"
    cp = camp_of(nm, grp)
    arch = np.where(MULTI[ti, ja] == 1, "MULTI_SHELL",
           np.where(PURE[ti, ja] == 1, "PURE_SINGLE",
           np.where(ZTC2Y[ti, ja] == 0, "NO_ZT_2Y", "OTHER_ZT")))
    rows.append(pd.DataFrame(dict(camp=cp, sp=sp, arch=arch, ex5=ex5, ex20=ex20, exma=exma)))

adf = pd.concat(rows, ignore_index=True)
print("=== PART 1: YOUZI MEMORY ARCHETYPE EXCESS BY CAMP (TRAIN 21-24 vs STRICT OOS 25-26, 120 bps) ===")
for cp in ["机器人", "科技与其他制造", "周期能源", "大消费", "医疗"]:
    print(f"\n[{cp}]")
    sc = adf[adf.camp == cp]
    for a in ["PURE_SINGLE", "MULTI_SHELL", "NO_ZT_2Y", "OTHER_ZT"]:
        tr = sc[(sc.sp == "TR_21_24") & (sc.arch == a)]
        oo = sc[(sc.sp == "OOS_25_26") & (sc.arch == a)]
        if len(tr) < 15 or len(oo) < 10: continue
        print(f"  {a:13} | TR(n={len(tr):4d}): MA5={tr.exma.mean():+5.2f}% D5={tr.ex5.mean():+5.2f}% D20={tr.ex20.mean():+5.2f}% | OOS(n={len(oo):4d}): MA5={oo.exma.mean():+5.2f}% D5={oo.ex5.mean():+5.2f}% D20={oo.ex20.mean():+5.2f}%")

# --- PART 2: CONSUMER LIQUIDITY / SIZE FLOOR ABLATION (fixing 10-15yi micro-cap zombie flaw!) ---
def rk(x, asc=True): return pd.Series(x).rank(ascending=asc, pct=True).fillna(0.5).to_numpy(dtype=np.float64)
ws_c = ws[ws["l3_name"].isin(CONS_SEGS)].copy()
c_modes = [
    ("C0_原消费V2(无流动性底线)", 0.0, 0.0, False),
    ("C1_加底线(流通>=20亿+日均>=0.8亿)", 20.0, 0.8, False),
    ("C2_加底线(流通>=25亿+日均>=1.0亿)", 25.0, 1.0, False),
    ("C3_加底线(流通>=25亿+日均>=1.0亿+剔游资壳)", 25.0, 1.0, True),
    ("C4_加底线(流通>=30亿+日均>=1.5亿)", 30.0, 1.5, False),
]
c_res = []
dec_examples = {m[0]: [] for m in c_modes}
for _, sr in ws_c.iterrows():
    tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr["l3_name"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes.get(nm, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    ja = np.array(js, dtype=np.int32)
    r20 = RET20[ti, ja]; ret = RET[ti, ja]; zt20 = ZT20[ti, ja]; fm = FMCAP[ti, ja]; a20 = AMT20[ti, ja]
    inf = EV_INF[ti, ja]; wash = EV_WASH[ti, ja]; inc = EV_INC[ti, ja]; mild = EV_MILD[ti, ja]; zbr = ZBR180[ti, ja]
    msw = MULTI[ti, ja]
    sc = 1.0 * rk(r20, False) + 0.6 * (zt20 == 0).astype(float) + 0.5 * zbr + 0.5 * ((inf > 0) | (wash > 0) | (inc > 0)).astype(float) - 0.6 * mild - 0.4 * rk(ret, True)

    o0 = O[bi, ja]; end20 = min(T, bi + 20); nd20 = end20 - bi; ck = C[bi:end20, ja]
    rm = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    d5_a = rm[min(4, nd20 - 1), :] - FRIC; d20_a = rm[nd20 - 1, :] - FRIC
    nd15 = min(T, bi + 15) - bi; ma5_a = np.full(len(ja), np.nan, np.float32)
    for ci_k, j in enumerate(ja):
        ek = nd15 - 1
        for k in range(2, nd15):
            if np.isfinite(C[bi+k,j]) and np.isfinite(MA5[bi+k,j]) and np.isfinite(C[bi+k-1,j]) and np.isfinite(MA5[bi+k-1,j]) and C[bi+k,j]<MA5[bi+k,j] and C[bi+k-1,j]<MA5[bi+k-1,j]:
                ek = k; break
        if np.isfinite(rm[ek, ci_k]): ma5_a[ci_k] = float(rm[ek, ci_k]) - FRIC
    if not np.isfinite(d20_a).any(): continue
    b5, b20, bma = float(np.nanmean(d5_a)), float(np.nanmean(d20_a)), float(np.nanmean(ma5_a))

    for lbl, fm_min, amt_min, drop_shell in c_modes:
        ok = np.ones(len(ja), bool)
        if fm_min > 0: ok &= np.isfinite(fm) & (fm >= fm_min)
        if amt_min > 0: ok &= np.isfinite(a20) & (a20 >= amt_min)
        if drop_shell: ok &= (msw == 0)
        ix = np.where(ok)[0]
        if len(ix) < 2: ix = np.arange(len(ja))  # graceful fallback
        top2 = ix[np.argsort(-sc[ix])[:2]]
        c_res.append(dict(lbl=lbl, yr=tdt[:4], sp="TR" if tdt <= "2024-12-31" else "OOS",
                          fm_med=float(np.nanmedian(fm[top2])), amt_med=float(np.nanmedian(a20[top2])),
                          ex5=float(np.nanmean(d5_a[top2])) - b5, ex20=float(np.nanmean(d20_a[top2])) - b20,
                          exma=float(np.nanmean(ma5_a[top2])) - bma))
        if tdt >= "2026-12-10":
            dec_examples[lbl].append((tdt, nm, [(cd2nm.get(cds[int(ja[q])], cds[int(ja[q])]), round(float(fm[q]) if np.isfinite(fm[q]) else -1, 1), round(float(a20[q]) if np.isfinite(a20[q]) else -1, 2)) for q in top2]))

cdf = pd.DataFrame(c_res)
print("\n=== PART 2: CONSUMER LIQUIDITY/SIZE FLOOR ABLATION (Top2 EW, 582 WAVES, 120 bps) ===")
for lbl, _, _, _ in c_modes:
    g = cdf[cdf.lbl == lbl]; tr, oo = g[g.sp == "TR"], g[g.sp == "OOS"]
    yd = " ".join(f"{yr}:{sub.ex20.mean():+4.2f}" for yr, sub in g.groupby("yr"))
    print(f"  {lbl:36} | 中位市值={oo.fm_med.median():4.1f}亿 日均={oo.amt_med.median():4.2f}亿 | TR: MA5={tr.exma.mean():+5.2f}% D20={tr.ex20.mean():+5.2f}% | OOS: MA5={oo.exma.mean():+5.2f}% D5={oo.ex5.mean():+5.2f}% D20={oo.ex20.mean():+5.2f}% | 逐年D20:[{yd}]")

print("\nDec 2026 Concrete Picks Comparison (C2 vs C3):")
for lbl in ["C2_加底线(流通>=25亿+日均>=1.0亿)", "C3_加底线(流通>=25亿+日均>=1.0亿+剔游资壳)"]:
    print(f"  [{lbl}]")
    for tdt, nm, ps in dec_examples[lbl]:
        print(f"    {tdt} {nm:12}: {ps}")
print(f"\nDONE Step 3 in {time.time()-t0:.2f}s")
