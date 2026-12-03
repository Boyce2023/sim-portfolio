#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_forensic_nov_and_5b_exact.py
1. Inspect exact Nov-Dec 2026 triggers of B1/B1c/C1/C3/C4 to understand wins vs traps.
2. Inspect launch structure & daily rhythm of top 20 Phase 3 (2026-11..12) winners (pre-ignition state, MA discipline, volume, theme, first/second wave).
"""
import json
import sqlite3
import numpy as np
import pandas as pd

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

g = df.groupby("ticker", sort=False)
df["zt_cnt_15d"] = g["is_zt"].transform(lambda s: s.rolling(15, min_periods=1).sum())
df["zt_cnt_25d"] = g["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
df["max_streak_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())
df["max_streak_30d"] = g["streak"].transform(lambda s: s.rolling(30, min_periods=1).max())
df["high_20d"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max())
df["high_60d"] = g["adj_high"].transform(lambda s: s.rolling(60, min_periods=20).max())
df["prev_high_20d"] = g["high_20d"].shift(1)
df["prev_high_60d"] = g["high_60d"].shift(1)
df["above_ma20_20d"] = (df["adj_close"] >= df["ma20"]).astype(int).groupby(df["ticker"]).transform(lambda s: s.rolling(20, min_periods=15).mean())
df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
df["next_date"] = g["date_str"].shift(-1)
df["next_open_pct"] = g["open_pct"].shift(-1)
df["next_adj_open"] = g["adj_open"].shift(-1)
df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
df["next_open_raw"] = g["open"].shift(-1)
for k in [2, 3, 4, 5]:
    df[f"fut_c{k}"] = g["adj_close"].shift(-k)
    df[f"ret_h{k}_net030"] = (df[f"fut_c{k}"] / df["next_adj_open"] - 1.0 - 0.003) * 100.0

nov = df[(df["next_date"] >= "2026-11-01") & (~df["code"].isin(st_u)) & (df["next_open_raw"] > 0) & (~df["next_is_yizi"])].copy()
nov["is_20cm"] = nov["code"].str.startswith(("30", "68"))
nov["name"] = nov["code"].map(lambda c: name_map.get(c, ""))

print("=== 1. NOV B1c TRADES (WHY IT LOST) ===")
b1c = nov[(~nov["is_20cm"]) & (nov["zt_cnt_25d"] >= 3) & (nov["amt20_yi"] >= 10.0) & (nov["above_ma20_20d"] >= 0.85) & (~nov["prev_is_zt"]) & (nov["is_zt"]) & (nov["next_open_pct"] <= 0.055)]
print(b1c[["code", "name", "date_str", "next_date", "next_open_pct", "streak", "zt_cnt_25d", "max_streak_30d", "ret_20d", "amt_yi", "ret_h3_net030", "ret_h5_net030"]].to_string(index=False))

print("\n=== 2. NOV B1 TRADES (WHY IT MADE +2.86%) ===")
b1 = nov[(~nov["is_20cm"]) & (nov["max_streak_20d"] >= 3) & (~nov["prev_is_zt"]) & (nov["is_zt"]) & (nov["amt_yi"] >= 8.0) & (nov["adj_close"] >= nov["ma20"]) & (nov["next_open_pct"] <= 0.055)]
print(b1[["code", "name", "date_str", "next_date", "next_open_pct", "max_streak_20d", "ret_20d", "amt_yi", "ret_h3_net030", "ret_h5_net030"]].to_string(index=False))

print("\n=== 3. EXACT DAILY TIMELINE OF TOP PHASE 3 WINNERS (OCT 20 .. DEC 02) ===")
p3_targets = ["002242.SZ", "600410.SH", "688629.SH", "688820.SH", "000530.SZ", "002148.SZ", "002685.SZ", "301391.SZ", "301313.SZ", "002579.SZ", "002261.SZ", "000158.SZ"]
for tk in p3_targets:
    sub = df[(df["ticker"] == tk) & (df["date_str"] >= "2026-10-20")].copy()
    sub["ret_pct"] = (sub["ret_1d"] * 100).round(2)
    sub["op_pct"] = (sub["open_pct"] * 100).round(2)
    sub["amt_yi"] = sub["amt_yi"].round(1)
    sub["turn_pct"] = (sub["turn"] * 100).round(1)
    sub["dist_ma5"] = ((sub["adj_close"] / sub["ma5"] - 1) * 100).round(1)
    sub["dist_ma10"] = ((sub["adj_close"] / sub["ma10"] - 1) * 100).round(1)
    sub["dist_ma20"] = ((sub["adj_close"] / sub["ma20"] - 1) * 100).round(1)
    print(f"\n-- {tk} {name_map.get(tk[:6], '')} --")
    print(sub[["date_str", "open", "close", "op_pct", "ret_pct", "turn_pct", "amt_yi", "streak", "dist_ma5", "dist_ma10", "dist_ma20"]].to_string(index=False))
