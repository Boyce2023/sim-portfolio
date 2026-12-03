#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3d_inspect_winners_and_refine.py
1. Inspect exact trades in Ph3 (2026-11..12) and Ph2b (2026-10) for C_V1 and B_V3.
2. Test sensitivity of B_V3 (Anti-Nuclear Monster Rebound) and C_V1 (20cm Trend Re-Acceleration) without overfitting.
3. Also test 10cm+20cm "Landmark Trend Pullback Re-Acceleration" (combining 华胜天成/华丰科技/盛合晶微/九阳股份 11-17!)
   to see what distinguishes the TRUE 11-12月 money-printing engine!
"""
import json
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"

df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
name_map = {}
conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
    if c6 and nm:
        name_map[str(c6).zfill(6)] = nm
conn_c.close()

idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
hs300 = {dt: float(v) for dt, v in idx_d["sh000300"].items()} if isinstance(idx_d["sh000300"], dict) else {}

df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
g = df.groupby("ticker", sort=False)
df["zt_cnt_20d"] = g["is_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())
df["zt_cnt_30d"] = g["is_zt"].transform(lambda s: s.rolling(30, min_periods=1).sum())
df["max_streak_25d"] = g["streak"].transform(lambda s: s.rolling(25, min_periods=1).max())
df["max_ret20_20d"] = g["ret_20d"].transform(lambda s: s.rolling(20, min_periods=1).max())
df["max_ret10_20d"] = g["ret_10d"].transform(lambda s: s.rolling(20, min_periods=1).max())
df["high_20d"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max())
df["prev_high_20d"] = g["high_20d"].shift(1)
df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
df["prev_ret_1d"] = g["ret_1d"].shift(1)
df["min_ret_3d"] = g["ret_1d"].transform(lambda s: s.rolling(3, min_periods=1).min())
df["prev_min_ret_3d"] = g["min_ret_3d"].shift(1)
df["dist_ma5"] = df["adj_close"] / df["ma5"] - 1.0
df["dist_ma10"] = df["adj_close"] / df["ma10"] - 1.0
df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
df["prev_dist_ma20"] = g["dist_ma20"].shift(1)
df["amt_ratio20"] = df["amt_yi"] / df["amt20_yi"].replace(0, np.nan)
df["next_date"] = g["date_str"].shift(-1)
df["next_open_pct"] = g["open_pct"].shift(-1)
df["next_adj_open"] = g["adj_open"].shift(-1)
df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
df["next_open_raw"] = g["open"].shift(-1)
for k in [2, 3, 4, 5]:
    df[f"fut_c{k}"] = g["adj_close"].shift(-k)
    df[f"fut_d{k}"] = g["date_str"].shift(-k)
    df[f"ret_h{k}"] = (df[f"fut_c{k}"] / df["next_adj_open"] - 1.0 - 0.003) * 100.0

all_dates = sorted(df["date_str"].unique())
date_pos = {d: i for i, d in enumerate(all_dates)}

m = (
    (df["date_str"] >= "2026-01-01")
    & (df["date_str"] <= "2026-11-27")
    & (~df["code"].isin(st_u))
    & (df["next_open_raw"] > 0)
    & (~df["next_is_yizi"])
)
cand = df[m].copy()
cand["is_20cm"] = cand["code"].str.startswith(("30", "68"))
cand["is_10cm"] = ~cand["is_20cm"]
cand["is_sz"] = cand["code"].str.startswith(("00", "30"))
cand["name"] = cand["code"].map(lambda c: name_map.get(c, ""))

print("=== 1. ALL Ph3 (2026-11..12) TRADES OF B_V3_AntiNuclear ===")
bv3 = cand[
    cand["is_10cm"]
    & (cand["zt_cnt_20d"] >= 3)
    & (cand["amt_yi"] >= 15.0)
    & (cand["prev_ret_1d"] <= -0.07)
    & (cand["is_zt"])
    & (cand["dist_ma20"].between(0.0, 0.40))
    & (cand["next_open_pct"] <= 0.055)
    & (cand["next_date"] >= "2026-10-01")
]
print(bv3[["code", "name", "date_str", "next_date", "next_open_pct", "prev_ret_1d", "amt_yi", "dist_ma20", "ret_h2", "ret_h3", "ret_h4", "ret_h5"]].to_string(index=False))

print("\n=== 2. ALL Ph3 (2026-11..12) TRADES OF C_V1_20cm_MA20Pullback ===")
cv1 = cand[
    cand["is_20cm"]
    & (cand["amt_yi"] >= 10.0)
    & (cand["max_ret20_20d"] >= 0.30)
    & (cand["prev_dist_ma20"].between(-0.05, 0.18))
    & (cand["ret_1d"] >= 0.12)
    & (cand["dist_ma20"].between(0.05, 0.35))
    & (cand["next_open_pct"] <= 0.05)
    & (cand["next_date"] >= "2026-11-01")
]
print(cv1[["code", "name", "date_str", "next_date", "next_open_pct", "ret_1d", "amt_yi", "float_mv_yi", "prev_dist_ma20", "dist_ma20", "ret_h2", "ret_h3", "ret_h4", "ret_h5"]].to_string(index=False))


def scan_grid(label, mask, hcol="ret_h4"):
    s = cand[mask & cand[hcol].notna()].sort_values(["next_date", "amt_yi"], ascending=[True, False])
    kept = []
    last_d = {}
    for _, r in s.iterrows():
        tk, nd = r["ticker"], r["next_date"]
        if tk in last_d and (date_pos[nd] - date_pos[last_d[tk]]) < 5:
            continue
        last_d[tk] = nd
        kept.append(r)
    if not kept:
        print(f"{label}: 0")
        return
    s = pd.DataFrame(kept)
    print(f"\n--- {label} (exit={hcol}) ---")
    for ph, d0, d1 in [
        ("26Q1", "2026-01-01", "2026-03-31"),
        ("Ph1(04-06)", "2026-04-01", "2026-06-30"),
        ("Ph2(07-10)", "2026-07-01", "2026-10-31"),
        ("Ph3(11-12)", "2026-11-01", "2026-12-02"),
    ]:
        sp = s[(s["next_date"] >= d0) & (s["next_date"] <= d1)]
        if len(sp) == 0:
            print(f"  {ph:10s}: n=0")
            continue
        wr = (sp[hcol] > 0).mean() * 100
        avg = sp[hcol].mean()
        med = sp[hcol].median()
        dcol = f"fut_d{hcol[-1]}"
        ex = np.mean([rr[hcol] - (hs300[rr[dcol]] / hs300[rr["date_str"]] - 1.0) * 100.0 for _, rr in sp.iterrows() if rr["date_str"] in hs300 and rr[dcol] in hs300])
        by_d = sp.groupby("next_date")[hcol].mean()
        mult = float(np.prod(1.0 + by_d / 100.0))
        print(f"  {ph:10s}: n={len(sp):3d} ({len(by_d):2d}d), win={wr:5.1f}%, avg={avg:+6.2f}%, med={med:+6.2f}%, ex300={ex:+6.2f}%, mult={mult:.3f}x")


print("\n=== 3. SENSITIVITY GRID FOR B_AntiNuclear & C_20cm_PullbackSurge ===")
# B_AntiNuclear variations (broader prev_min_ret_3d <= -5% or prev_ret <= -5%, amt >= 10yi / 12yi / 15yi, SZ vs All)
scan_grid("B_AntiNuc_1 (prev_ret<=-5%, zt20>=2, amt>=12yi, dist20<=0.40, op<=5.5%)",
          cand["is_10cm"] & (cand["zt_cnt_20d"] >= 2) & (cand["amt_yi"] >= 12.0) & (cand["prev_ret_1d"] <= -0.05) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"] <= 0.055), "ret_h3")
scan_grid("B_AntiNuc_2 (prev_min3d<=-6%, zt20>=3, amt>=12yi, dist20<=0.40, op<=5.5%)",
          cand["is_10cm"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 12.0) & (cand["prev_min_ret_3d"] <= -0.06) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"] <= 0.055), "ret_h3")
scan_grid("B_AntiNuc_3_SZ (SZ10, prev_min3d<=-5%, zt20>=3, amt>=12yi, dist20<=0.40, op<=5.5%)",
          cand["is_10cm"] & cand["is_sz"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 12.0) & (cand["prev_min_ret_3d"] <= -0.05) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"] <= 0.055), "ret_h3")
scan_grid("B_AntiNuc_4_15yi (prev_min3d<=-6%, zt20>=3, amt>=15yi, dist20<=0.40, op<=5.5%)",
          cand["is_10cm"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 15.0) & (cand["prev_min_ret_3d"] <= -0.06) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"] <= 0.055), "ret_h3")

# C_20cm variations
scan_grid("C_20cm_1 (amt>=15yi, max_ret20>=0.30, prev_d20 in [-0.05,0.20], ret>=12%, op<=5%)",
          cand["is_20cm"] & (cand["amt_yi"] >= 15.0) & (cand["max_ret20_20d"] >= 0.30) & (cand["prev_dist_ma20"].between(-0.05, 0.20)) & (cand["ret_1d"] >= 0.12) & (cand["dist_ma20"].between(0.05, 0.35)) & (cand["next_open_pct"] <= 0.05), "ret_h4")
scan_grid("C_20cm_2_BigMV (float_mv>=60yi, amt>=15yi, max_ret20>=0.25, prev_d20 in [-0.05,0.20], ret>=10%, amt_ratio>=1.5, op<=5%)",
          cand["is_20cm"] & (cand["float_mv_yi"] >= 60.0) & (cand["amt_yi"] >= 15.0) & (cand["max_ret20_20d"] >= 0.25) & (cand["prev_dist_ma20"].between(-0.05, 0.20)) & (cand["ret_1d"] >= 0.10) & (cand["amt_ratio20"] >= 1.5) & (cand["dist_ma20"].between(0.03, 0.35)) & (cand["next_open_pct"] <= 0.05), "ret_h4")
scan_grid("C_20cm_3_PureZT_Pullback (is_zt, amt>=10yi, prev_d20 in [-0.05,0.22], max_ret20>=0.25, op<=6%)",
          cand["is_20cm"] & (cand["is_zt"]) & (cand["amt_yi"] >= 10.0) & (cand["max_ret20_20d"] >= 0.25) & (cand["prev_dist_ma20"].between(-0.05, 0.22)) & (cand["next_open_pct"] <= 0.06), "ret_h4")
scan_grid("C_20cm_4_MegaCap (float_mv>=100yi, amt>=20yi, prev_d20 in [-0.05,0.18], ret>=10%, op<=4%)",
          cand["is_20cm"] & (cand["float_mv_yi"] >= 100.0) & (cand["amt_yi"] >= 20.0) & (cand["prev_dist_ma20"].between(-0.05, 0.18)) & (cand["ret_1d"] >= 0.10) & (cand["dist_ma20"] >= 0.03) & (cand["next_open_pct"] <= 0.04), "ret_h5")
