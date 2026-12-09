#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part2_fangong_slow_and_wipeout_audit.py — 5Y DEV + 2026 OOS audit of TypeB ice-wipeout + slow-rebound supplement for s_fangong."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent

panel = pd.read_parquet(SIM / "backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet")
panel.index = panel.index.astype(str).str[:10]
feat = pq.read_table(
    SIM / "data/feature_store/stock_flow_chip_pit.parquet",
    columns=["date","code6","name","is_st","listed_days","open","high","low","close","pre_close","ret","open_ret","amt_yi","amt_20d_mean","float_mv_yi","is_zt","is_yizi","is_dt","dd_from_20d_high"]
).to_pandas()
feat["date"] = feat["date"].astype(str).str[:10]
feat = feat.sort_values(["code6","date"])
g = feat.groupby("code6")
feat["hi60"] = g["high"].transform(lambda s: s.rolling(60, min_periods=20).max())
feat["dd60_pre"] = (feat["pre_close"] / feat["hi60"].shift(1) - 1.0)
feat["t1_open"] = g["open"].shift(-1)
feat["t1_open_ret"] = g["open_ret"].shift(-1)
feat["t1_yizi"] = g["is_yizi"].shift(-1).fillna(False)
feat["t5_close"] = g["close"].shift(-5)
feat["t6_open"] = g["open"].shift(-6)
feat["t5_dt"] = g["is_dt"].shift(-5).fillna(False)

# Daily breadth & 60d drawdown of equal-weight A-shares and CSI300
non_bj = ~feat["code6"].str.startswith(("8","4","92"))
up_ratio = feat[non_bj].groupby("date").apply(lambda x: (x["ret"] > 0).mean(), include_groups=False).rename("up_ratio")
p = panel.join(up_ratio)
ew_nav = (1.0 + p["ew_ret"].fillna(0.0)).cumprod()
c3_nav = (1.0 + p["c3_ret"].fillna(0.0)).cumprod()
p["ew_dd60"] = ew_nav / ew_nav.rolling(60, min_periods=20).max() - 1.0
p["c3_dd60"] = c3_nav / c3_nav.rolling(60, min_periods=20).max() - 1.0
p["dd60_min3"] = np.minimum(p["ew_dd60"], p["c3_dd60"]).rolling(3, min_periods=1).min()
p["is_tb_wipe"] = (p["cand34_cnt"] >= 3) & (p["promo34_cnt"] == 0) & (p["c3_ret"] <= 0)
p["is_ta_wipe"] = (p["cand34_cnt"] >= 3) & (p["promo34_cnt"] == 0) & (p["c3_ret"] > 0)
p["tb_5d"] = p["is_tb_wipe"].rolling(5, min_periods=1).max().astype(int)
p["wipe_5d"] = (p["is_tb_wipe"] | p["is_ta_wipe"]).rolling(5, min_periods=1).max().astype(int)
p["c3_fwd5"] = (c3_nav.shift(-5) / c3_nav - 1.0)
p["t50_nav"] = (1.0 + p["top50_ret"].fillna(0.0)).cumprod()
p["t50_fwd5"] = (p["t50_nav"].shift(-5) / p["t50_nav"] - 1.0)

# Load index klines for exact CYB / CSI1000 daily ret
idx = json.load(open(SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
for nm, k in [("csi1000","sh000852"), ("cyb","sz399006"), ("c300","sh000300")]:
    if k in idx:
        s = pd.Series({str(dt)[:10]: float(v) for dt, v in idx[k].items()}).sort_index()
        p[f"{nm}_ret"] = s.pct_change()

# Original s_fangong T0_TAPE trigger vs candidate Side-B slow-rebound / TypeB triggers (with 8d cooldown)
def pick_top3_20cm_ret(t0_dt: str, cost: float = 0.003) -> float:
    sub = feat[(feat["date"] == t0_dt) & (feat["code6"].str.startswith(("300","301","688","689"))) & (~feat["is_st"].eq(True))].copy()
    sub = sub[(sub["listed_days"] >= 30) & (sub["close"] >= 1.5) & (sub["amt_20d_mean"] >= 2.0)]
    up_sh = (sub["high"] - sub["close"]) / np.maximum(sub["high"] - sub["low"], 1e-6)
    sub = sub[(sub["dd60_pre"] <= -0.20) & (sub["ret"] >= 0.05) & (up_sh < 0.25) & (~sub["t1_yizi"]) & (sub["t1_open_ret"].between(-0.03, 0.06))]
    if sub.empty:
        return np.nan
    # Pure M4 ranking proxy: high T0 ret + deep dd60 + strong amt liquidity
    sub["rk_sc"] = sub["ret"].rank(pct=True) + (-sub["dd60_pre"]).rank(pct=True) + sub["amt_yi"].rank(pct=True)
    top3 = sub.sort_values("rk_sc", ascending=False).head(3)
    ex = np.where(top3["t5_dt"], top3["t6_open"].fillna(top3["t5_close"]), top3["t5_close"])
    rets = ex / (top3["t1_open"] * 1.002) - 1.0 - cost
    return float(np.nanmean(rets))

p = p[(p.index >= "2021-01-01") & (p.index <= "2026-12-01")].copy()
orig_t0 = ((p.get("cyb_ret", 0) >= 0.035) | (p.get("c300_ret", p["c3_ret"]) >= 0.025) | (p.get("csi1000_ret", 0) >= 0.035)) & (p["up_ratio"] >= 0.82) & (p["dd60_min3"] <= -0.06)

variants = {
    "V0_原版反攻(T0_TAPE)": orig_t0,
    "V1_普跌团灭次日直接买20cm": p["is_tb_wipe"] & (p["dd60_min3"] <= -0.06),
    "V2_普跌团灭后5日内遇慢涨修复(普涨>=80%且指数>=+1.5%)": (p["tb_5d"] == 1) & (p["up_ratio"] >= 0.80) & (p["ew_ret"] >= 0.015) & (p["dd60_min3"] <= -0.06) & (~orig_t0),
    "V3_任意3/4板团灭后5日内遇普涨>=82%(放宽指数线至2.0%)": (p["wipe_5d"] == 1) & (p["up_ratio"] >= 0.82) & ((p.get("csi1000_ret", 0) >= 0.020) | (p["ew_ret"] >= 0.020)) & (p["dd60_min3"] <= -0.06) & (~orig_t0),
    "V4_纯慢涨修复补盲(普涨>=85%且中证1000>=+2.5%且深跌)": (p["up_ratio"] >= 0.85) & (p.get("csi1000_ret", 0) >= 0.025) & (p["dd60_min3"] <= -0.06) & (~orig_t0),
}

print("=== PART 2: 跷跷板B端普跌团灭 & 慢涨补盲 -> 20cm Top3 5日持有 (30bps/80bps, 8日冷却) ===")
summary = {}
for vname, mask in variants.items():
    dts = list(p.index[mask.fillna(False)])
    picked, last_i = [], -99
    all_idx = list(p.index)
    d2i = {d: i for i, d in enumerate(all_idx)}
    for dt in dts:
        if d2i[dt] - last_i > 8:
            picked.append(dt); last_i = d2i[dt]
    r30, r80, c3s, t50s = [], [], [], []
    for dt in picked:
        v30 = pick_top3_20cm_ret(dt, 0.003)
        v80 = pick_top3_20cm_ret(dt, 0.008)
        if pd.notna(v30):
            r30.append((dt, v30)); r80.append((dt, v80))
            c3s.append(float(p.loc[dt, "c3_fwd5"]))
            t50s.append(float(p.loc[dt, "t50_fwd5"]))
    df_r = pd.DataFrame(r30, columns=["dt","r30"])
    df_r["r80"] = [x[1] for x in r80]
    df_r["c3"] = c3s
    df_r["t50"] = t50s
    dv = df_r[df_r["dt"] < "2026-01-01"]
    oo = df_r[df_r["dt"] >= "2026-01-01"]
    print(f"  {vname:46s} | 全期N={len(df_r):2d} 均30b={df_r['r30'].mean()*100:+5.2f}% 80b={df_r['r80'].mean()*100:+5.2f}% 胜={(df_r['r30']>0).mean()*100:4.1f}% 超300={(df_r['r30'].mean()-df_r['c3'].mean())*100:+5.2f}% | DEV(N={len(dv):2d})={dv['r30'].mean()*100 if len(dv) else 0:+5.2f}% | OOS26(N={len(oo):2d})={oo['r30'].mean()*100 if len(oo) else 0:+5.2f}% | 同期Top50={df_r['t50'].mean()*100:+5.2f}%")
    summary[vname] = {"n": len(df_r), "dates": df_r["dt"].tolist(), "avg30": round(df_r["r30"].mean()*100,2) if len(df_r) else None, "oos_n": len(oo), "oos30": round(oo["r30"].mean()*100,2) if len(oo) else None}
(OUT_DIR / "part2_fangong_sideb.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
