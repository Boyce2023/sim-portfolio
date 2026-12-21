#!/opt/homebrew/bin/python3.13
"""W5 Part B3 (QFQ-adjusted): Low-DOF composite Top1/Top2 vs Track EW + 24m + 80bps 1-slot + CSI300 + Q8 audit."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
OUT = RD / "w5_astock2_track_alpha"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}
all_pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1_days = ssot[ssot["c1_buy"] == True].copy().reset_index(drop=True)
csi = json.loads((OUT / "csi300_2y_cache.json").read_text())

fc_cols = [
    "date", "code6", "name", "is_st", "open", "high", "low", "close", "pre_close",
    "ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "ret_5d", "ret_20d", "ret_60d",
    "amt_20d_mean", "zt_cnt_20d", "tox_90d", "reg_risk_10d", "fund_cnt_strict_pit",
]
df_fc = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
    .select(fc_cols)
    .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01") & pl.col("code6").is_in(all_pool_codes))
    .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
    .collect(engine="streaming")
    .to_pandas()
)
df_fc["vr20"] = np.where(df_fc["amt_20d_mean"] > 0, df_fc["amt_yi"] / df_fc["amt_20d_mean"], np.nan)
df_fc["is_20cm"] = df_fc["code6"].str.startswith(("30", "68"))
fc_by_dt = {dt: g.set_index("code6") for dt, g in df_fc.groupby("dt")}

def load_ad(p):
    return (
        pl.scan_parquet(p)
        .select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
              .then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(all_pool_codes))
        .with_columns([
            (pl.col("open") / pl.col("qfq")).alias("adj_open"),
            (pl.col("close") / pl.col("qfq")).alias("adj_close"),
        ])
        .select(["dt", "code", "adj_open", "adj_close", "qfq"])
        .collect(engine="streaming")
    )

ad = pl.concat([
    load_ad(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"),
    load_ad(ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"),
], how="vertical").unique(subset=["dt", "code"], keep="first")

dts = sorted(ad["dt"].unique().to_list()); dt2i = {d: i for i, d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c: j for j, c in enumerate(cds)}
O = np.full((len(dts), len(cds)), np.nan, np.float32)
C = np.full((len(dts), len(cds)), np.nan, np.float32)
Q = np.full((len(dts), len(cds)), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32)
ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri, ci] = ad["adj_open"].to_numpy(); C[ri, ci] = ad["adj_close"].to_numpy(); Q[ri, ci] = ad["qfq"].to_numpy()
del ad

C_df = pd.DataFrame(C)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim_arr = np.array([0.195 if c.startswith(("30", "68")) else 0.095 for c in cds], dtype=np.float32)
unbuyable = (~np.isfinite(O)) | (O <= 0) | (~np.isfinite(PC)) | (PC <= 0) | ((O / PC - 1.0) >= (lim_arr[None, :] - 0.003))
open_gap = np.where((O > 0) & (PC > 0), (O / PC - 1.0) * 100.0, np.nan)

def csi_ret(d0: str, d1: str) -> float:
    if d0 in csi and d1 in csi and csi[d0]["open"] > 0:
        return (csi[d1]["close"] / csi[d0]["open"] - 1.0) * 100.0
    return np.nan

def eval_basket(codes_list: list[str], buy_dt: str, friction_bps: float = 80.0):
    if not codes_list or buy_dt not in dt2i: return None
    i0 = dt2i[buy_dt]
    js = [cd2j[c] for c in codes_list if c in cd2j and not unbuyable[i0, cd2j[c]]]
    if not js: return None
    o0 = O[i0, js]
    end = min(len(dts), i0 + 15); nd = end - i0
    ck = C[i0:end, js]
    rmat = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    curve = np.nanmean(rmat, axis=1)
    if not np.isfinite(curve).any(): return None
    bi = int(np.nanargmax(curve))
    mx, dd = float(curve[bi]), float(np.nanmin(curve))
    d5, d10 = float(curve[min(4, nd - 1)]), float(curve[min(9, nd - 1)])
    ex_rets, ex_days, ex_dts = [], [], []
    for col_idx, j in enumerate(js):
        ek = nd - 1
        for k in range(2, nd):
            cc, mm, cp, mp = C[i0+k, j], MA5[i0+k, j], C[i0+k-1, j], MA5[i0+k-1, j]
            if np.isfinite(cc) and np.isfinite(mm) and np.isfinite(cp) and np.isfinite(mp) and (cc < mm) and (cp < mp):
                ek = k; break
        rv = rmat[ek, col_idx]
        if np.isfinite(rv):
            ex_rets.append(float(rv) - friction_bps / 100.0)
            ex_days.append(ek + 1)
            ex_dts.append(dts[i0 + ek])
    if not ex_rets: return None
    d5_dt = dts[i0 + min(4, nd - 1)]
    csi_d5 = csi_ret(buy_dt, d5_dt)
    csi_ma = float(np.nanmean([csi_ret(buy_dt, ed) for ed in ex_dts]))
    return mx, bi + 1, d5, d10, float(np.mean(ex_rets)), dd, float(np.mean(ex_days)), d5 - friction_bps / 100.0, csi_d5, csi_ma, ex_dts[0]

PROTOS = [
    "00_原赛道等权",
    "P1_20cm当日领涨Top1(无回退全池)",
    "P2_20cm当日领涨Top2等权",
    "P3_20cm竞价领涨Top1(剔一字,无回退)",
    "P4_20cm竞价领涨Top2等权(剔一字)",
    "P5_三维弹性秩(20cm+小流通+放量领涨)Top1",
    "P6_三维弹性秩(20cm+小流通+放量领涨)Top2",
    "P7_四维含竞价(20cm+小盘+5日势+竞价)Top1",
    "P8_四维含竞价(20cm+小盘+5日势+竞价)Top2",
    "P9_20cm竞价领涨+流动性(>=1.5亿)Top1",
    "P10_20cm竞价温和起爆(+0.5至+8%)Top1",
    "P11_20cm竞价温和起爆(+0.5至+8%)Top2",
    "P12_机游共振(公募>=3+<=150亿+20cm优先)竞价Top1",
]

rows = []
for _, srow in c1_days.iterrows():
    dt, bdt, nm1 = srow["trade_date"], srow["buy_date"], srow["l3_name_1"]
    if dt not in fc_by_dt or bdt not in dt2i: continue
    bi = dt2i[bdt]
    fdt = fc_by_dt[dt]
    in_c = [c for c in seg_to_codes.get(nm1, []) if c in fdt.index and c in cd2j and not unbuyable[bi, cd2j[c]]]
    if not in_c: continue
    pdf = fdt.loc[in_c].copy()
    pdf = pdf[~pdf["is_st"].fillna(False)]
    if pdf.empty: continue
    pdf["auc_gap"] = [float(open_gap[bi, cd2j[c]]) for c in pdf.index]
    clean = pdf[(pdf["tox_90d"].fillna(0) == 0) & (pdf["reg_risk_10d"].fillna(0) == 0)]
    work = (clean if len(clean) >= 2 else pdf).copy()

    work["rk_20cm"] = work["is_20cm"].astype(float)
    work["rk_small"] = work["real_free_mcap_yi"].rank(ascending=False, pct=True).fillna(0.5)
    work["rk_ret1"] = work["ret"].rank(ascending=True, pct=True).fillna(0.5)
    work["rk_ret5"] = work["ret_5d"].rank(ascending=True, pct=True).fillna(0.5)
    work["rk_vr"] = work["vr20"].rank(ascending=True, pct=True).fillna(0.5)
    work["rk_auc"] = work["auc_gap"].rank(ascending=True, pct=True).fillna(0.5)
    work["sc3"] = work["rk_20cm"] + work["rk_small"] + 0.5 * work["rk_ret1"] + 0.5 * work["rk_vr"]
    work["sc4"] = work["rk_20cm"] + work["rk_small"] + work["rk_ret5"] + work["rk_auc"]

    w20 = work[work["is_20cm"]]
    p20 = w20 if len(w20) >= 1 else work
    p20_liq = w20[w20["amt_20d_mean"].fillna(0) >= 1.5]
    p20_liq = p20_liq if len(p20_liq) >= 1 else p20
    p20_mild = w20[(w20["auc_gap"] >= 0.5) & (w20["auc_gap"] <= 8.0)]
    p20_mild = p20_mild if len(p20_mild) >= 1 else work[(work["auc_gap"] >= 0.5) & (work["auc_gap"] <= 8.0)]
    p20_mild = p20_mild if len(p20_mild) >= 1 else p20
    p_jy = work[(work["fund_cnt_strict_pit"].fillna(0) >= 3) & (work["real_free_mcap_yi"].fillna(999) <= 150)]
    p_jy20 = p_jy[p_jy["is_20cm"]]
    p_jy_use = p_jy20 if len(p_jy20) >= 1 else (p_jy if len(p_jy) >= 1 else p20)

    baskets = {
        "00_原赛道等权": pdf.index.tolist(),
        "P1_20cm当日领涨Top1(无回退全池)": p20.sort_values("ret", ascending=False).head(1).index.tolist(),
        "P2_20cm当日领涨Top2等权": p20.sort_values("ret", ascending=False).head(2).index.tolist(),
        "P3_20cm竞价领涨Top1(剔一字,无回退)": p20.sort_values("auc_gap", ascending=False).head(1).index.tolist(),
        "P4_20cm竞价领涨Top2等权(剔一字)": p20.sort_values("auc_gap", ascending=False).head(2).index.tolist(),
        "P5_三维弹性秩(20cm+小流通+放量领涨)Top1": work.sort_values("sc3", ascending=False).head(1).index.tolist(),
        "P6_三维弹性秩(20cm+小流通+放量领涨)Top2": work.sort_values("sc3", ascending=False).head(2).index.tolist(),
        "P7_四维含竞价(20cm+小盘+5日势+竞价)Top1": work.sort_values("sc4", ascending=False).head(1).index.tolist(),
        "P8_四维含竞价(20cm+小盘+5日势+竞价)Top2": work.sort_values("sc4", ascending=False).head(2).index.tolist(),
        "P9_20cm竞价领涨+流动性(>=1.5亿)Top1": p20_liq.sort_values("auc_gap", ascending=False).head(1).index.tolist(),
        "P10_20cm竞价温和起爆(+0.5至+8%)Top1": p20_mild.sort_values("auc_gap", ascending=False).head(1).index.tolist(),
        "P11_20cm竞价温和起爆(+0.5至+8%)Top2": p20_mild.sort_values("auc_gap", ascending=False).head(2).index.tolist(),
        "P12_机游共振(公募>=3+<=150亿+20cm优先)竞价Top1": p_jy_use.sort_values("auc_gap", ascending=False).head(1).index.tolist(),
    }
    base_e = eval_basket(baskets["00_原赛道等权"], bdt)
    if base_e is None: continue
    for pnm in PROTOS:
        ev = eval_basket(baskets[pnm], bdt)
        if ev is None: continue
        rows.append({
            "trade_date": dt, "buy_date": bdt, "exit_dt0": ev[10], "ym": dt[:7], "yr": dt[:4], "l3": nm1,
            "proto": pnm, "codes": ",".join(baskets[pnm]),
            "mx15": ev[0], "pk": ev[1], "d5": ev[2], "d10": ev[3], "ma5_net": ev[4], "dd15": ev[5], "hold_d": ev[6],
            "d5_net": ev[7], "csi_d5": ev[8], "csi_ma": ev[9],
            "ex_mx15": ev[0] - base_e[0], "ex_d5": ev[2] - base_e[2], "ex_ma5": ev[4] - base_e[4],
        })

res = pd.DataFrame(rows)
res.to_parquet(OUT / "w5_combo_protos_c1_263d.parquet", index=False)

# CSI300 full 2Y buy-and-hold (2025-01-03 open -> 2026-12-18 close)
csi_2y = csi_ret("2025-01-03", "2026-12-18")
csi_25 = csi_ret("2025-01-03", "2025-12-31")
csi_26 = csi_ret("2026-01-05", "2026-12-18")
print(f"CSI300 Buy&Hold Benchmark: 2Y={csi_2y:+.2f}% | 2025={csi_25:+.2f}% | 2026={csi_26:+.2f}%")
print(f"\n=== W5 COMPOSITE PROTOTYPES ON C1 {c1_days.shape[0]}d (QFQ + 24M + 80bps + ExTop5 + 1-SLOT MA5 & D5) ===")
sum_rows = []
for pnm in PROTOS:
    sub = res[res.proto == pnm].sort_values("buy_date")
    s25, s26 = sub[sub.yr == "2025"], sub[sub.yr == "2026"]
    mp15 = sum(g.ex_mx15.mean() > 0 for _, g in sub.groupby("ym"))
    mp5 = sum(g.ex_d5.mean() > 0 for _, g in sub.groupby("ym"))
    mpma = sum(g.ex_ma5.mean() > 0 for _, g in sub.groupby("ym"))
    mc = sub["ym"].nunique()
    ex5_ma = sub.sort_values("ma5_net").iloc[:-5].ma5_net.mean()
    ex5_d5 = sub.sort_values("d5_net").iloc[:-5].d5_net.mean()
    # 1-slot sequential: MA5 exit vs fixed D5 exit
    nav_m, tr_m, fi = 1.0, 0, -1
    for _, tr in sub.iterrows():
        bi = dt2i[tr.buy_date]
        if bi <= fi: continue
        nav_m *= (1.0 + tr.ma5_net / 100.0); tr_m += 1; fi = bi + int(round(tr.hold_d)) - 1
    nav_d, tr_d, fi = 1.0, 0, -1
    for _, tr in sub.iterrows():
        bi = dt2i[tr.buy_date]
        if bi <= fi: continue
        nav_d *= (1.0 + tr.d5_net / 100.0); tr_d += 1; fi = bi + 4
    ex_csi_ma = (nav_m - 1.0) * 100.0 - csi_2y
    ex_csi_d5 = (nav_d - 1.0) * 100.0 - csi_2y
    rec = dict(proto=pnm, n=len(sub), mx15=round(sub.mx15.mean(),2), med15=round(sub.mx15.median(),2),
               ex15=round(sub.ex_mx15.mean(),2), ex15_25=round(s25.ex_mx15.mean(),2), ex15_26=round(s26.ex_mx15.mean(),2),
               d5=round(sub.d5.mean(),2), ex_d5=round(sub.ex_d5.mean(),2), ex5_d5=round(ex5_d5,2),
               ma5=round(sub.ma5_net.mean(),2), ex5_ma=round(ex5_ma,2), ex_ma5=round(sub.ex_ma5.mean(),2),
               ex_ma25=round(s25.ex_ma5.mean(),2), ex_ma26=round(s26.ex_ma5.mean(),2),
               dd=round(sub.dd15.mean(),2), m15=mp15, m5=mp5, mma=mpma, mc=mc,
               slot_ma=round(nav_m,2), tr_ma=tr_m, ex_csi_ma=round(ex_csi_ma,1),
               slot_d5=round(nav_d,2), tr_d5=tr_d, ex_csi_d5=round(ex_csi_d5,1))
    sum_rows.append(rec)
    print(f"  {pnm:40} | 15d={rec['mx15']:5.2f}%(中{rec['med15']:5.2f}%,超{rec['ex15']:+5.2f}% [{rec['ex15_25']:+5.2f}/{rec['ex15_26']:+5.2f}]) | D5={rec['d5']:+5.2f}%(超{rec['ex_d5']:+5.2f}%) | MA5净={rec['ma5']:+5.2f}%(Ex5:{rec['ex5_ma']:+5.2f}%,超{rec['ex_ma5']:+5.2f}% [{rec['ex_ma25']:+5.2f}/{rec['ex_ma26']:+5.2f}]) DD={rec['dd']:5.2f}% | 24月={mp15}/{mp5}/{mpma} | MA5单仓={nav_m:.2f}x(超300:{ex_csi_ma:+.0f}%) D5单仓={nav_d:.2f}x(超300:{ex_csi_d5:+.0f}%)")
pd.DataFrame(sum_rows).to_csv(OUT / "w5_combo_summary_c1_263d.csv", index=False)

# Q8 Extreme Top-5 & Bottom-5 Audit on P3 & P1
for chk_p in ["P3_20cm竞价领涨Top1(剔一字,无回退)", "P1_20cm当日领涨Top1(无回退全池)"]:
    print(f"\n=== Q8 AUDIT TOP-5 & BOT-5 MA5 TRADES: {chk_p} ===")
    sub = res[res.proto == chk_p].sort_values("ma5_net")
    for lbl, sl in [("BOT-5", sub.head(5)), ("TOP-5", sub.tail(5).iloc[::-1])]:
        for _, r in sl.iterrows():
            c0 = r.codes.split(",")[0]
            i0, i1, j = dt2i[r.buy_date], dt2i[r.exit_dt0], cd2j[c0]
            print(f"  {lbl} {r.trade_date}->{r.buy_date}..{r.exit_dt0} {c0} ({r.l3}) | adjO={O[i0,j]:.2f} adjC={C[i1,j]:.2f} qfq={Q[i0,j]:.3f}->{Q[i1,j]:.3f} | ma5_net={r.ma5_net:+.2f}% mx15={r.mx15:+.2f}%")
print(f"DONE B3 in {time.time()-t0:.2f}s")
