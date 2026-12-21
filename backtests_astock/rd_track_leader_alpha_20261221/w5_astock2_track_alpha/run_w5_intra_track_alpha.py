#!/opt/homebrew/bin/python3.13
"""W5 (astock2): Intra-track elastic leader study on C1 266 buy days (24m) + Buwen 71-stock peer audit."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
OUT = RD / "w5_astock2_track_alpha"
OUT.mkdir(parents=True, exist_ok=True)
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

# 1. Load 221 taxonomy + C1 476-day SSOT + CSI300 cache
raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}
all_pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
ssot_r = ssot[ssot["c1_buy"].notna()].copy()
ssot_r["c1_buy"] = ssot_r["c1_buy"].astype(bool)

# 2. Load strictly PIT stock_flow_chip_pit.parquet (2024-11-01..2026-12-18) for 221-pool stocks ONLY (zero valuation cols!)
fc_cols = [
    "date", "code6", "name", "board_type", "is_st", "open", "high", "low", "close", "pre_close",
    "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct",
    "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20",
    "turn_20d_mean", "amt_20d_mean", "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d",
    "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "rzjme_yi", "rz_amt_share",
    "reg_risk_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit", "fund_cnt_qoq",
    "fund_hold_pct_float", "top50_pm_curr_yr_cnt",
]
df_fc = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
    .select(fc_cols)
    .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01") & pl.col("code6").is_in(all_pool_codes))
    .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
    .collect(engine="streaming")
    .to_pandas()
)
# Also merge a_daily + delisted for exact forward daily open/close curves (T+1..T+15 + MA5 exit)
def load_ad(p):
    return (
        pl.scan_parquet(p)
        .select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
              .then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(all_pool_codes))
        .with_columns([
            (pl.col("open") / pl.col("qfq")).alias("open"),
            (pl.col("close") / pl.col("qfq")).alias("close"),
        ])
        .select(["dt", "code", "open", "close"])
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
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32)
ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri, ci] = ad["open"].to_numpy(); C[ri, ci] = ad["close"].to_numpy()
del ad

# Precompute MA5 matrix on C (for live MA5 break exit: 2 consecutive closes below MA5, max 15d)
C_df = pd.DataFrame(C)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim_arr = np.array([0.195 if c.startswith(("30", "68")) else 0.095 for c in cds], dtype=np.float32)
# Strictly unbuyable open: limit-up open (within 0.5% of limit) OR halted (open<=0)
unbuyable_open = (~np.isfinite(O)) | (O <= 0) | (~np.isfinite(PC)) | (PC <= 0) | ((O / PC - 1.0) >= (lim_arr[None, :] - 0.003))
open_gap_mat = np.where((O > 0) & (PC > 0), (O / PC - 1.0) * 100.0, np.nan)

# Index df_fc by dt for O(1) lookup
df_fc["vr20"] = np.where(df_fc["amt_20d_mean"] > 0, df_fc["amt_yi"] / df_fc["amt_20d_mean"], np.nan)
df_fc["is_20cm"] = df_fc["code6"].str.startswith(("30", "68"))
df_fc["cpos"] = np.where((df_fc["high"] - df_fc["low"]) > 0, (df_fc["close"] - df_fc["low"]) / (df_fc["high"] - df_fc["low"]), 0.5)
fc_by_dt = {dt: g.set_index("code6") for dt, g in df_fc.groupby("dt")}
print(f"LOADED fc={len(df_fc)} rows, px={O.shape} in {time.time()-t0:.2f}s")

def stock_outcomes(codes_list: list[str], buy_dt: str, friction_bps: float = 80.0):
    """Equal-weight buyable stocks at buy_dt open -> (max15, peak_d, d5, d10, ma5_exit_net, dd15)."""
    if not codes_list or buy_dt not in dt2i:
        return None
    i0 = dt2i[buy_dt]
    js = [cd2j[c] for c in codes_list if c in cd2j and not unbuyable_open[i0, cd2j[c]]]
    if not js:
        return None
    o0 = O[i0, js]
    end = min(len(dts), i0 + 15)
    nd = end - i0
    ck = C[i0:end, js]
    rmat = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    curve = np.nanmean(rmat, axis=1)
    if not np.isfinite(curve).any():
        return None
    bi = int(np.nanargmax(curve))
    mx, dd = float(curve[bi]), float(np.nanmin(curve))
    d5 = float(curve[min(4, nd - 1)])
    d10 = float(curve[min(9, nd - 1)])
    # Live MA5 exit per stock: exit at first close k>=2 where C[k]<MA5[k] and C[k-1]<MA5[k-1], else end of 15d
    ma5_rets = []
    for col_idx, j in enumerate(js):
        ex_k = nd - 1
        for k in range(2, nd):
            c_cur, m_cur = C[i0 + k, j], MA5[i0 + k, j]
            c_prv, m_prv = C[i0 + k - 1, j], MA5[i0 + k - 1, j]
            if np.isfinite(c_cur) and np.isfinite(m_cur) and np.isfinite(c_prv) and np.isfinite(m_prv):
                if (c_cur < m_cur) and (c_prv < m_prv):
                    ex_k = k; break
        r_ex = rmat[ex_k, col_idx]
        if np.isfinite(r_ex):
            ma5_rets.append(float(r_ex) - friction_bps / 100.0)
    ma5_net = float(np.mean(ma5_rets)) if ma5_rets else np.nan
    return mx, bi + 1, d5, d10, ma5_net, dd

def select_top(pool_df: pd.DataFrame, buy_i: int, score_col: str, asc: bool = False, k: int = 1, filt_mask=None) -> list[str]:
    sub = pool_df if filt_mask is None else pool_df[filt_mask]
    if sub.empty:
        return []
    # Strictly filter to buyable at buy_i open (PIT realistic execution, no limit-up fantasy!)
    buy_ok = [c for c in sub.index if (c in cd2j) and (not unbuyable_open[buy_i, cd2j[c]])]
    sub = sub.loc[buy_ok]
    if sub.empty:
        return []
    sub = sub.dropna(subset=[score_col]) if score_col in sub.columns else sub
    if sub.empty:
        return []
    return sub.sort_values(score_col, ascending=asc).head(k).index.tolist()

# Evaluate all selectors on C1 buy days (n=266) & all 475 signal days
SELECTORS = [
    "00_原赛道等权(全可买)",
    "A1_20cm全池等权",
    "A2_20cm当日领涨Top1",
    "A3_20cm成交中军Top1",
    "A4_10cm全池等权",
    "A5_10cm当日领涨Top1",
    "B1_小自由流通市值Top1",
    "B2_机游共振30至150亿领涨Top1",
    "B3_大成交中军Top1",
    "B4_最大流通市值老龙Top1",
    "C1_T日领涨先锋Top1",
    "C2_T日放量倍数Top1",
    "C3_近5日趋势龙Top1",
    "C4_近20日波段龙Top1",
    "C5_剔近60日老龙后新龙Top1",
    "C6_低位(20d后半)放量起爆Top1",
    "D1_近20日涨停基因龙Top1",
    "D2_近60日涨停基因龙Top1",
    "D3_低毒干净筹码放量实体阳Top1",
    "E1_有公募覆盖中盘(<150亿)领涨Top1",
    "E2_公募新进增仓(qoq>0)领涨Top1",
    "E3_融资净买占比最高Top1",
    "E4_机游龙虎榜净买Top1",
    "F1_0925竞价高开领涨Top1(剔一字)",
    "F2_0925竞价+1至+5%内中军Top1",
    "F3_20cm竞价高开Top1(剔一字)",
    "F4_0925竞价+1至+5%内20cm或小中盘Top1",
]

res_rows = []
for _, srow in ssot_r.iterrows():
    dt, buy_dt, nm1 = srow["trade_date"], srow["buy_date"], srow["l3_name_1"]
    if dt not in fc_by_dt or buy_dt not in dt2i: continue
    buy_i = dt2i[buy_dt]
    codes = seg_to_codes.get(nm1, [])
    fdt = fc_by_dt[dt]
    in_codes = [c for c in codes if c in fdt.index]
    if not in_codes: continue
    pdf = fdt.loc[in_codes].copy()
    # Attach buy_dt open gap (strictly observable at 09:25 before open execution!)
    pdf["auc_gap"] = [float(open_gap_mat[buy_i, cd2j[c]]) if c in cd2j else np.nan for c in pdf.index]
    pdf = pdf[~pdf["is_st"].fillna(False)]
    if pdf.empty: continue

    # Compute track baseline (all buyable)
    base_codes = [c for c in pdf.index if c in cd2j and not unbuyable_open[buy_i, cd2j[c]]]
    b_out = stock_outcomes(base_codes, buy_dt)
    if b_out is None: continue

    picks = {}
    picks["00_原赛道等权(全可买)"] = base_codes
    m20 = pdf["is_20cm"]
    m10 = ~pdf["is_20cm"]
    picks["A1_20cm全池等权"] = [c for c in pdf[m20].index if c in base_codes]
    picks["A2_20cm当日领涨Top1"] = select_top(pdf, buy_i, "ret", False, 1, m20)
    picks["A3_20cm成交中军Top1"] = select_top(pdf, buy_i, "amt_20d_mean", False, 1, m20)
    picks["A4_10cm全池等权"] = [c for c in pdf[m10].index if c in base_codes]
    picks["A5_10cm当日领涨Top1"] = select_top(pdf, buy_i, "ret", False, 1, m10)

    picks["B1_小自由流通市值Top1"] = select_top(pdf, buy_i, "real_free_mcap_yi", True, 1)
    picks["B2_机游共振30至150亿领涨Top1"] = select_top(pdf, buy_i, "ret", False, 1, (pdf["real_free_mcap_yi"] >= 30) & (pdf["real_free_mcap_yi"] <= 150))
    picks["B3_大成交中军Top1"] = select_top(pdf, buy_i, "amt_20d_mean", False, 1)
    picks["B4_最大流通市值老龙Top1"] = select_top(pdf, buy_i, "float_mv_yi", False, 1)

    picks["C1_T日领涨先锋Top1"] = select_top(pdf, buy_i, "ret", False, 1)
    picks["C2_T日放量倍数Top1"] = select_top(pdf, buy_i, "vr20", False, 1)
    picks["C3_近5日趋势龙Top1"] = select_top(pdf, buy_i, "ret_5d", False, 1)
    picks["C4_近20日波段龙Top1"] = select_top(pdf, buy_i, "ret_20d", False, 1)
    q75_60 = pdf["ret_60d"].quantile(0.75) if pdf["ret_60d"].notna().sum() >= 4 else 999
    picks["C5_剔近60日老龙后新龙Top1"] = select_top(pdf, buy_i, "ret", False, 1, pdf["ret_60d"] <= q75_60)
    q50_20 = pdf["ret_20d"].median() if pdf["ret_20d"].notna().any() else 999
    picks["C6_低位(20d后半)放量起爆Top1"] = select_top(pdf, buy_i, "vr20", False, 1, pdf["ret_20d"] <= q50_20)

    picks["D1_近20日涨停基因龙Top1"] = select_top(pdf, buy_i, "zt_cnt_20d", False, 1, pdf["zt_cnt_20d"] >= 1)
    picks["D2_近60日涨停基因龙Top1"] = select_top(pdf, buy_i, "zt_cnt_60d", False, 1, pdf["zt_cnt_60d"] >= 1)
    clean_m = (pdf["tox_90d"].fillna(0) == 0) & (pdf["reg_risk_10d"].fillna(0) == 0) & (pdf["cpos"] >= 0.65) & (pdf["turn_pct"] >= 2.0) & (pdf["turn_pct"] <= 18.0)
    picks["D3_低毒干净筹码放量实体阳Top1"] = select_top(pdf, buy_i, "vr20", False, 1, clean_m)

    picks["E1_有公募覆盖中盘(<150亿)领涨Top1"] = select_top(pdf, buy_i, "ret", False, 1, (pdf["fund_cnt_strict_pit"].fillna(0) >= 3) & (pdf["real_free_mcap_yi"] <= 150))
    picks["E2_公募新进增仓(qoq>0)领涨Top1"] = select_top(pdf, buy_i, "ret", False, 1, pdf["fund_cnt_qoq"].fillna(0) > 0)
    picks["E3_融资净买占比最高Top1"] = select_top(pdf, buy_i, "rz_amt_share", False, 1, pdf["rzjme_yi"].fillna(0) > 0)
    lhb_m = (pdf["lhb_inst_net_yi"].fillna(0) + pdf["lhb_youzi_net_yi"].fillna(0)) > 0
    picks["E4_机游龙虎榜净买Top1"] = select_top(pdf, buy_i, "ret", False, 1, lhb_m)

    picks["F1_0925竞价高开领涨Top1(剔一字)"] = select_top(pdf, buy_i, "auc_gap", False, 1)
    auc_h = (pdf["auc_gap"] >= 1.0) & (pdf["auc_gap"] <= 5.0)
    picks["F2_0925竞价+1至+5%内中军Top1"] = select_top(pdf, buy_i, "amt_20d_mean", False, 1, auc_h)
    picks["F3_20cm竞价高开Top1(剔一字)"] = select_top(pdf, buy_i, "auc_gap", False, 1, m20)
    picks["F4_0925竞价+1至+5%内20cm或小中盘Top1"] = select_top(pdf, buy_i, "ret_5d", False, 1, auc_h & (m20 | (pdf["real_free_mcap_yi"] <= 120)))

    for sname in SELECTORS:
        cs = picks.get(sname) or []
        so = stock_outcomes(cs, buy_dt)
        if so is None: continue
        res_rows.append({
            "trade_date": dt, "buy_date": buy_dt, "ym": dt[:7], "yr": dt[:4],
            "c1_buy": bool(srow["c1_buy"]), "l3": nm1, "group": srow["group_1"],
            "selector": sname, "n_picked": len(cs), "top_code": cs[0] if cs else "",
            "mx15": so[0], "pk": so[1], "d5": so[2], "d10": so[3], "ma5_net": so[4], "dd15": so[5],
            "base_mx15": b_out[0], "base_d5": b_out[2], "base_d10": b_out[3], "base_ma5": b_out[4], "base_dd15": b_out[5],
        })

rdf = pd.DataFrame(res_rows)
rdf["ex_mx15"] = rdf["mx15"] - rdf["base_mx15"]
rdf["ex_d5"] = rdf["d5"] - rdf["base_d5"]
rdf["ex_ma5"] = rdf["ma5_net"] - rdf["base_ma5"]
rdf.to_parquet(OUT / "w5_selector_daily_results.parquet", index=False)

# Summarize on C1 buy days (n=266) across ALL 24 MONTHS!
c1_df = rdf[rdf["c1_buy"]].copy()
sum_rows = []
print(f"\n=== W5 SINGLE-DIMENSION AUDIT ON C1_BUY (266d, 24 MONTHS) ===")
for sname in SELECTORS:
    sub = c1_df[c1_df["selector"] == sname]
    if len(sub) < 15: continue
    s25, s26 = sub[sub.yr == "2025"], sub[sub.yr == "2026"]
    # Monthly win rate vs original track benchmark across 24 months
    mp, mc, md5p = 0, 0, 0
    for ym, g in sub.groupby("ym"):
        mc += 1
        if g["ex_mx15"].mean() > 0: mp += 1
        if g["ex_d5"].mean() > 0: md5p += 1
    ge10 = (sub.mx15 >= 10).mean() * 100
    lt5 = (sub.mx15 < 5).mean() * 100
    rec = {
        "selector": sname, "n": len(sub), "cov_pct": round(len(sub)/max(1, c1_df["trade_date"].nunique())*100, 1),
        "mx15_avg": round(sub.mx15.mean(), 2), "mx15_med": round(sub.mx15.median(), 2),
        "ex_mx15": round(sub.ex_mx15.mean(), 2), "ex_mx15_25": round(s25.ex_mx15.mean(), 2) if len(s25) else np.nan,
        "ex_mx15_26": round(s26.ex_mx15.mean(), 2) if len(s26) else np.nan,
        "d5_avg": round(sub.d5.mean(), 2), "ex_d5": round(sub.ex_d5.mean(), 2),
        "d10_avg": round(sub.d10.mean(), 2), "ma5_net": round(sub.ma5_net.mean(), 2), "ex_ma5": round(sub.ex_ma5.mean(), 2),
        "dd15_avg": round(sub.dd15.mean(), 2), "ge10_pct": round(ge10, 1), "lt5_pct": round(lt5, 1),
        "m_pos": mp, "m_tot": mc, "m_d5_pos": md5p,
    }
    sum_rows.append(rec)
    print(f"  {sname:28} n={len(sub):3d}({rec['cov_pct']:4.0f}%) | 15d={rec['mx15_avg']:5.2f}%(中{rec['mx15_med']:5.2f}%,超赛道{rec['ex_mx15']:+5.2f}% [25:{rec['ex_mx15_25']:+5.2f} 26:{rec['ex_mx15_26']:+5.2f}]) | D5={rec['d5_avg']:+5.2f}%(超{rec['ex_d5']:+5.2f}%) MA5净={rec['ma5_net']:+5.2f}%(超{rec['ex_ma5']:+5.2f}%) DD={rec['dd15_avg']:5.2f}% | 24月胜={mp:2d}/{mc:2d}(D5胜{md5p:2d})")

pd.DataFrame(sum_rows).to_csv(OUT / "w5_selector_summary_c1_266d.csv", index=False)
print(f"SAVED w5_selector_summary_c1_266d.csv in {time.time()-t0:.2f}s")
