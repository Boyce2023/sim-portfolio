#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_03_pit_extremes_and_redlines.py — Audit A1 PIT, Top-5 extremes vs a_daily QFQ/yizi/delisted, W3 leak, W1 PIT."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
BASE = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELIST_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"

print("=== 1. A1_TAPE_IDENTITY_5Y_PIT STRICT PIT AUDIT ===")
a1 = pd.read_parquet(BASE / "a1_tape_identity_5y_pit.parquet")
print(f"A1 shape={a1.shape}, min_dt={a1['trade_date'].min()}, max_dt={a1['trade_date'].max()}, dup_keys={a1.duplicated(['trade_date','code6']).sum()}")
# Verify sample of 20 stocks against raw a_daily.parquet & stock_flow_chip_pit.parquet
sample_codes = ["300502", "600315", "603119", "688143", "300871", "688585"]
ad_raw = pd.read_parquet(DAILY_PQ, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor", "volume", "amount"])
ad_raw["code6"] = ad_raw["ticker"].astype(str).str.slice(0, 6)
ad_raw["dt"] = ad_raw["date"].astype(str).str.slice(0, 10)
ad_sub = ad_raw[ad_raw["code6"].isin(sample_codes) & (ad_raw["dt"] >= "2024-11-01")].sort_values(["code6", "dt"]).copy()
ad_sub["qfq"] = np.where((ad_sub["qfq_factor"] > 0) & np.isfinite(ad_sub["qfq_factor"]), ad_sub["qfq_factor"], 1.0)
ad_sub["adj_open"] = ad_sub["open"] / ad_sub["qfq"]
ad_sub["adj_c_calc"] = ad_sub["close"] / ad_sub["qfq"]
ad_sub["ret_calc"] = ad_sub.groupby("code6")["adj_c_calc"].pct_change()
ad_sub["amt_yi_calc"] = ad_sub["amount"] / 1e8
ad_sub["amt_5d_calc"] = ad_sub.groupby("code6")["amt_yi_calc"].transform(lambda s: s.rolling(5, min_periods=1).mean())
ad_sub["amt_20d_calc"] = ad_sub.groupby("code6")["amt_yi_calc"].transform(lambda s: s.rolling(20, min_periods=1).mean())
ad_sub["vr5_calc"] = ad_sub["amt_5d_calc"] / ad_sub["amt_20d_calc"]

a1_sub = a1[a1["code6"].isin(sample_codes) & (a1["trade_date"] >= "2025-01-01")].merge(
    ad_sub[["dt", "code6", "ret_calc", "vr5_calc", "amt_yi_calc", "amt_20d_calc"]],
    left_on=["trade_date", "code6"], right_on=["dt", "code6"], how="inner"
)
ret_diff = (a1_sub["ret"] - a1_sub["ret_calc"]).abs()
# Also check correlation with NEXT day ret (buy_date) to prove ZERO T+1 leakage!
ad_sub["next_ret"] = ad_sub.groupby("code6")["ret_calc"].shift(-1)
a1_sub2 = a1_sub.merge(ad_sub[["dt", "code6", "next_ret"]], on=["dt", "code6"], how="left")
print(f"A1 ret vs a_daily same-day adj_close ret: max_abs_err={ret_diff.max():.6f}, med_err={ret_diff.median():.6f}")
print(f"A1 ret corr with same-day ret={a1_sub2['ret'].corr(a1_sub2['ret_calc']):.6f}, corr with T+1 ret={a1_sub2['ret'].corr(a1_sub2['next_ret']):.4f}")
# Check 300502 ex-div day 2026-06-11 in A1!
chk_300502 = a1[(a1["code6"] == "300502") & (a1["trade_date"].between("2026-06-09", "2026-06-15"))][["trade_date", "open", "close", "pre_close", "ret", "open_ret", "intraday_ret"]]
print("300502 around 2026-06-11 ex-div in A1:")
print(chk_300502.to_string(index=False))

# Check delisted coverage in 221 pools!
print("\n=== 2. DELISTED STOCK COVERAGE IN 221 POOLS ===")
l3_raw = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
pool_codes = {str(c).zfill(6) for segs in l3_raw["l1_segments"].values() for s in segs for c in s["codes"]}
delist = pd.read_parquet(DELIST_PQ, columns=["ticker", "date"])
delist_codes = set(delist["ticker"].astype(str).str.slice(0, 6).unique())
in_pool_delist = pool_codes & delist_codes
print(f"221-pool total codes={len(pool_codes)}, in a_delisted_daily={len(in_pool_delist)}: {sorted(in_pool_delist)[:10]}")
# Also check 300502 and all ex-div events in a_daily vs stock_flow_chip_pit
sfc_300502 = pd.read_parquet(SFC_PQ, columns=["date", "code6", "open", "close", "pre_close", "ret", "open_ret", "intraday_ret", "qfq_factor"], filters=[("code6", "==", "300502"), ("date", ">=", "2026-06-09"), ("date", "<=", "2026-06-15")])
print("300502 in stock_flow_chip_pit:")
print(sfc_300502.to_string(index=False))

# 3. Verify Top-5 Max & Min extremes across W1, W2, W4, W5, Research against raw a_daily QFQ!
print("\n=== 3. TOP-5 EXTREMES AUDIT AGAINST RAW a_daily QFQ & YIZI ===")
ad_full = pd.concat([
    pd.read_parquet(DAILY_PQ, columns=["date", "ticker", "open", "high", "low", "close", "qfq_factor", "volume"]),
    pd.read_parquet(DELIST_PQ, columns=["date", "ticker", "open", "high", "low", "close", "qfq_factor", "volume"]),
], ignore_index=True)
ad_full["code6"] = ad_full["ticker"].astype(str).str.slice(0, 6)
ad_full["dt"] = ad_full["date"].astype(str).str.slice(0, 10)
ad_full = ad_full[ad_full["dt"] >= "2024-12-01"].drop_duplicates(["dt", "code6"], keep="first").sort_values(["code6", "dt"])
ad_full["qfq"] = np.where((ad_full["qfq_factor"] > 0) & np.isfinite(ad_full["qfq_factor"]), ad_full["qfq_factor"], 1.0)
ad_full["ao"] = ad_full["open"] / ad_full["qfq"]
ad_full["ac"] = ad_full["close"] / ad_full["qfq"]
ad_full["prev_ac"] = ad_full.groupby("code6")["ac"].shift(1)
ad_full["prev_c"] = ad_full.groupby("code6")["close"].shift(1)
ad_full["open_gap_adj"] = (ad_full["ao"] / ad_full["prev_ac"] - 1.0) * 100.0
ad_full["is_yizi_raw"] = (ad_full["open"] == ad_full["high"]) & (ad_full["high"] == ad_full["low"]) & (ad_full["low"] == ad_full["close"]) & (ad_full["open_gap_adj"] >= 9.0)
px_lu = ad_full.set_index(["code6", "dt"])[["open", "close", "qfq", "ao", "ac", "open_gap_adj", "is_yizi_raw", "volume"]]
cal_all = sorted(ad_full["dt"].unique().tolist())
cal_idx = {d: i for i, d in enumerate(cal_all)}

def check_extremes_df(df_tr: pd.DataFrame, label: str, code_col: str, buy_col: str, ret_col: str, hold_days_col: str | None = None, fixed_h: int | None = None, cost_pct: float = 0.0):
    s = df_tr.dropna(subset=[ret_col]).copy()
    ext = pd.concat([s.nlargest(5, ret_col), s.nsmallest(5, ret_col)])
    yizi_cnt = 0
    qfq_chg_cnt = 0
    max_err = 0.0
    bad_rows = []
    for r in ext.itertuples(index=False):
        c6 = str(getattr(r, code_col)).zfill(6)
        bdt = str(getattr(r, buy_col))[:10]
        rep_r = float(getattr(r, ret_col))
        if (c6, bdt) not in px_lu.index:
            bad_rows.append((c6, bdt, "MISSING_BUY_DATE"))
            continue
        p_ent = px_lu.loc[(c6, bdt)]
        lim = 19.2 if c6.startswith(("30", "68")) else 9.2
        is_yz = bool(p_ent["is_yizi_raw"]) or (float(p_ent["open_gap_adj"]) >= lim)
        if is_yz:
            yizi_cnt += 1
            bad_rows.append((c6, bdt, f"YIZI/LIMIT_OPEN gap={p_ent['open_gap_adj']:.2f}%"))
        if hold_days_col or fixed_h:
            hd = int(round(float(getattr(r, hold_days_col)))) if hold_days_col else fixed_h
            bi = cal_idx.get(bdt)
            if bi is not None and bi + hd - 1 < len(cal_all):
                edt = cal_all[bi + hd - 1]
                if (c6, edt) in px_lu.index:
                    p_ex = px_lu.loc[(c6, edt)]
                    calc_r = (float(p_ex["ac"]) / float(p_ent["ao"]) - 1.0) * 100.0 - cost_pct
                    err = abs(calc_r - rep_r)
                    max_err = max(max_err, err)
                    if abs(float(p_ent["qfq"]) - float(p_ex["qfq"])) > 1e-4:
                        qfq_chg_cnt += 1
                    if err > 0.5:
                        bad_rows.append((c6, bdt, f"RET_DIFF rep={rep_r:.2f} vs raw_qfq={calc_r:.2f} (qfq {p_ent['qfq']:.3f}->{p_ex['qfq']:.3f})"))
    print(f"  [{label:26s}] checked 10 extremes (top5+bot5): yizi_leak={yizi_cnt}, qfq_crossings={qfq_chg_cnt}, max_ret_err={max_err:.4f}pp, issues={bad_rows}")

# W1: check trades_panel.parquet (single-stock strategies like youzi_pit, jingqi_pit)
w1_tp = pd.read_parquet(BASE / "w1_excel_recognition/trades_panel.parquet")
print(f"  [W1 trades_panel] rows={len(w1_tp)}, max r_live={w1_tp['r_live'].max():.2f}%, min r_live={w1_tp['r_live'].min():.2f}%, max t1_gap={w1_tp['t1_gap'].max():.2f}%")
w1_yz_bad = w1_tp[(w1_tp["strategy"] == "youzi_pit") & (w1_tp["t1_gap"] >= 19.5)]
print(f"  [W1 youzi_pit] t1_gap >= 19.5% count = {len(w1_yz_bad)}")

# W4: check panel_track_stocks_2y.parquet (06a / 06b picks)
w4_p = pd.read_parquet(BASE / "w4_cross_backtest/panel_track_stocks_2y.parquet")
w4_b = w4_p[(w4_p["has_zsxq"]) & (w4_p["avail_days"] >= 15) & (w4_p["track_rank"] == 1) & (w4_p["buyable"])].copy()
check_extremes_df(w4_b, "W4 panel live_ret (0bps)", "code6", "buy_date", "live_ret", hold_days_col="live_days", cost_pct=0.0)
check_extremes_df(w4_b, "W4 panel ret_d10 (0bps)", "code6", "buy_date", "ret_d10", fixed_h=10, cost_pct=0.0)

# W5: check w5_3way_precision_c1_263d.parquet (3WAY_D & W5_P3) — need code6 from re-running or checking parquet cols
w5_c1 = pd.read_parquet(BASE / "w5_astock2_track_alpha/w5_3way_precision_c1_263d.parquet")
print(f"  [W5 c1_263d] cols={w5_c1.columns.tolist()}, 3WAY_D top5 ma5={w5_c1[w5_c1['name'].str.contains('3WAY_D')].nlargest(5,'ma5')[['bdt','l3','ma5','hd']].to_dict('records')}")
print(f"  [W5 c1_263d] 3WAY_D bot5 ma5={w5_c1[w5_c1['name'].str.contains('3WAY_D')].nsmallest(5,'ma5')[['bdt','l3','ma5','hd']].to_dict('records')}")

# W3: check top2_elastic_leaders.csv & wave_stock_full_features_2024_2026.parquet extremes & LOOKAHEAD!
print("\n=== 4. W3 ZERO-OVERLAP LOOKAHEAD & DELISTED AUDIT ===")
w3_r = pd.read_parquet(BASE / "w3_elastic_leader_events/wave_stock_full_features_2024_2026.parquet")
w3_r["t0_dt"] = pd.to_datetime(w3_r["t0"])
w3_r["post5_ret_pct"] = ((1 + w3_r["stock_ret_pct"] / 100.0) / (1 + w3_r["launch5_ret_pct"] / 100.0) - 1.0) * 100.0
w3_r["post5_exc_pp"] = w3_r["post5_ret_pct"] - w3_r.groupby("wave_id")["post5_ret_pct"].transform("median")

# Check W3 top 5 stock_ret_pct & post5_ret_pct extremes
print("  W3 top 5 stock_ret_pct:", w3_r.nlargest(5, "stock_ret_pct")[["wave_id", "code6", "name", "stock_ret_pct", "launch5_ret_pct", "post5_ret_pct"]].to_dict("records"))
print("  W3 bot 5 stock_ret_pct:", w3_r.nsmallest(5, "stock_ret_pct")[["wave_id", "code6", "name", "stock_ret_pct", "launch5_ret_pct", "post5_ret_pct"]].to_dict("records"))

# CRITICAL TEST: Recompute W3 quad resonance using STRICTLY Day 0..4 (NO Day 5 peak!) and compare against W3's Day 0..5!
# Wait: check how many days after t0 max_vratio_l5 actually peaked (idx:idx+6 includes idx+5!)
# Also check how much of W3's post5_exc_pp comes from Day 5 (idx+5) return!
ad_w3 = ad_full.pivot(index="dt", columns="code6", values="ac").sort_index()
vol_w3 = ad_full.pivot(index="dt", columns="code6", values="volume").sort_index()
w3_dts = ad_w3.index.tolist()
w3_d2i = {d: i for i, d in enumerate(w3_dts)}

q_w3 = w3_r[(w3_r["is_low_crowding"] == 1) & (w3_r["is_broker_blindspot"] == 1) & (w3_r["has_event_or_clear"] == 1) & (w3_r["youzi_ignition"] == 1)].copy()
print(f"  W3 reported Quad Resonance n={len(q_w3)}, full_exc={q_w3['excess_med_pp'].mean():+.2f}pp, reported post5_exc={q_w3['post5_exc_pp'].mean():+.2f}pp (med={q_w3['post5_exc_pp'].median():+.2f}pp)")
# Compute Day 5 -> end AND Day 6 open -> end (truly tradeable AFTER observing Day 0..5!)
day5_rets, post6_rets, post6_open_rets = [], [], []
day5_vburst_only = 0
for r in q_w3.itertuples(index=False):
    c6, t0_s, tend_s = str(r.code6).zfill(6), str(r.t0)[:10], str(r.t_end)[:10]
    i0, ie = w3_d2i.get(t0_s), w3_d2i.get(tend_s)
    if i0 is None or ie is None or c6 not in ad_w3.columns or i0 + 6 >= len(w3_dts):
        day5_rets.append(np.nan); post6_rets.append(np.nan); continue
    c4 = ad_w3.iloc[i0 + 4][c6]
    c5 = ad_w3.iloc[i0 + 5][c6]
    ce = ad_w3.iloc[ie][c6]
    day5_rets.append((c5 / c4 - 1.0) * 100.0 if (pd.notna(c4) and pd.notna(c5) and c4 > 0) else np.nan)
    post6_rets.append((ce / c5 - 1.0) * 100.0 if (pd.notna(c5) and pd.notna(ce) and c5 > 0) else np.nan)
    # Check if vol burst >= 2.2 ONLY happened on Day 5 (idx+5) and NOT on Days 0..4!
    v_pre = vol_w3.iloc[max(0, i0-20):i0][c6].mean()
    if pd.notna(v_pre) and v_pre > 0:
        vr_0_4 = vol_w3.iloc[i0:i0+5][c6].max() / v_pre
        vr_5 = vol_w3.iloc[i0+5][c6] / v_pre
        if r.zt_in_launch5 == 0 and vr_0_4 < 2.2 and vr_5 >= 2.2:
            day5_vburst_only += 1
q_w3["day5_ret"] = day5_rets
q_w3["post6_ret"] = post6_rets
# Compute track median post6_ret for all stocks in same waves
all_post6 = []
for r in w3_r.itertuples(index=False):
    c6, t0_s, tend_s = str(r.code6).zfill(6), str(r.t0)[:10], str(r.t_end)[:10]
    i0, ie = w3_d2i.get(t0_s), w3_d2i.get(tend_s)
    if i0 is None or ie is None or c6 not in ad_w3.columns or i0 + 5 >= len(w3_dts):
        all_post6.append(np.nan); continue
    c5, ce = ad_w3.iloc[i0 + 5][c6], ad_w3.iloc[ie][c6]
    all_post6.append((ce / c5 - 1.0) * 100.0 if (pd.notna(c5) and pd.notna(ce) and c5 > 0) else np.nan)
w3_r["post6_ret"] = all_post6
w3_r["post6_exc_pp"] = w3_r["post6_ret"] - w3_r.groupby("wave_id")["post6_ret"].transform("median")
q_w3_p6 = w3_r.loc[q_w3.index, "post6_exc_pp"]
print(f"  W3 Quad rows triggered ONLY by Day-5 (idx+5) vol burst: {day5_vburst_only} / {len(q_w3)}")
print(f"  W3 Quad Day-5 single-day mean return (inside reported post5!): {np.nanmean(day5_rets):+.2f}%")
print(f"  W3 Quad TRUE post-Day5 (Day5 close -> end) exc vs track med: {q_w3_p6.mean():+.2f}pp (med={q_w3_p6.median():+.2f}pp) [vs W3 baseline all stocks post6_exc={w3_r['post6_exc_pp'].mean():+.2f}pp]")

# 5. Check W1 jigou PIT honesty
print("\n=== 5. W1 EXCEL JIGOU / YOUZI / JINGQI PIT AUDIT ===")
w1_ex = json.loads((BASE / "w1_excel_recognition/excel_222_parsed.json").read_text())
n_yz_end = sum(1 for v in w1_ex.values() for x in v["youzi"] if x.get("end"))
n_yz_tot = sum(1 for v in w1_ex.values() for x in v["youzi"])
n_jg_end = sum(1 for v in w1_ex.values() for x in v["jigou"] if x.get("end"))
n_jg_tot = sum(1 for v in w1_ex.values() for x in v["jigou"])
n_jq_end = sum(1 for v in w1_ex.values() for x in v["jingqi"] if x.get("end"))
n_jq_tot = sum(1 for v in w1_ex.values() for x in v["jingqi"])
print(f"W1 parsed entries with end date: youzi={n_yz_end}/{n_yz_tot}, jigou={n_jg_end}/{n_jg_tot}, jingqi={n_jq_end}/{n_jq_tot}")
