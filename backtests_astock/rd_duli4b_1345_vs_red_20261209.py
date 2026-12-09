#!/usr/bin/env python3
"""Backtest 独立四板: 13:45 red/green vs 15:00 close red/green (2026-10-15..12-08 & 2025-2026)."""
import json, urllib.request
import numpy as np
import pandas as pd

sfc = pd.read_parquet("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
sfc["date"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
sfc = sfc.sort_values(["code6", "date"]).reset_index(drop=True)

g = sfc.groupby("code6")
sfc["prev_streak"] = g["streak"].shift(1)
sfc["prev_amt"] = g["amt_yi"].shift(1)
sfc["next_open"] = g["open"].shift(-1)
sfc["next_high"] = g["high"].shift(-1)
sfc["next_low"] = g["low"].shift(-1)
sfc["next_close"] = g["close"].shift(-1)
sfc["next_is_zt"] = g["is_zt"].shift(-1)
sfc["next_is_dt"] = g["is_dt"].shift(-1)

sub = sfc[
    (sfc["date"] >= "2026-10-15") & (sfc["date"] <= "2026-12-08") &
    (sfc["code6"].str.startswith(("00", "60"))) & (~sfc["is_st"]) &
    (sfc["prev_streak"] == 4) & (~sfc["is_zt"]) & (~sfc["is_dt"]) &
    (sfc["zdjk_active"] == 0) & (sfc["halt_10d"] == 0)
].copy()

sub["hi_ret"] = (sub["high"] / sub["pre_close"] - 1.0) * 100.0
sub["op_ret"] = sub["open_ret"] * 100.0
sub["cl_ret"] = sub["ret"] * 100.0
sub["real_turn"] = sub["amt_yi"] / sub["real_free_mcap_yi"].replace(0, np.nan) * 100.0

def get_5m_times(code6, dt_str, pre_close):
    secid = ("1." if code6.startswith(("6", "9")) else "0.") + code6
    d8 = dt_str.replace("-", "")
    url = f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={secid}&fields1=f1,f2,f3&fields2=f51,f52,f53,f54,f55,f56&klt=5&fqt=0&beg={d8}&end={d8}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        j = json.loads(urllib.request.urlopen(req, timeout=8).read().decode("utf-8", errors="ignore"))
        kl = (j.get("data") or {}).get("klines") or []
        p1130 = p1345 = p1455 = None
        for line in kl:
            ps = line.split(",")
            ts, cl = ps[0], float(ps[2])
            if ts.endswith("11:30"): p1130 = cl
            if ts.endswith("13:45"): p1345 = cl
            if ts.endswith("14:55"): p1455 = cl
        f = lambda x: (x / pre_close - 1.0) * 100.0 if x else np.nan
        return f(p1130), f(p1345), f(p1455)
    except Exception:
        return np.nan, np.nan, np.nan

live_1209 = {}
c1208 = sub[sub["date"] == "2026-12-08"]["code6"].tolist()
if c1208:
    syms = ",".join(("sh" if c.startswith("6") else "sz") + c for c in c1208)
    txt = urllib.request.urlopen(urllib.request.Request(f"http://hq.sinajs.cn/list={syms}", headers={"Referer": "http://finance.sina.com.cn"}), timeout=8).read().decode("gbk", errors="ignore")
    for line in txt.strip().splitlines():
        if '="' in line:
            c = line.split("_")[-1].split("=")[0][2:]
            f = line.split('"')[1].split(",")
            if len(f) > 10:
                live_1209[c] = (float(f[1]), float(f[4]), float(f[5]), float(f[3]))

rows = []
for _, r in sub.sort_values("date").iterrows():
    r1130, r1345, r1455 = get_5m_times(r["code6"], r["date"], r["pre_close"])
    t1_cl = (r["next_close"] / r["close"] - 1.0) * 100.0 if pd.notna(r["next_close"]) else np.nan
    t1_hi = (r["next_high"] / r["close"] - 1.0) * 100.0 if pd.notna(r["next_high"]) else np.nan
    t1_zt = bool(r["next_is_zt"]) if pd.notna(r["next_is_zt"]) else False
    if r["date"] == "2026-12-08" and r["code6"] in live_1209:
        op, hi, lo, now = live_1209[r["code6"]]
        t1_cl = (now / r["close"] - 1.0) * 100.0
        t1_hi = (hi / r["close"] - 1.0) * 100.0
    f_core = (r["op_ret"] < 5.0) and (r["hi_ret"] < 9.5) and (r["real_turn"] >= 40.0)
    rows.append({
        "date": r["date"], "code6": r["code6"], "name": r["name"],
        "op": round(r["op_ret"], 2), "hi": round(r["hi_ret"], 2),
        "r1130": round(r1130, 2) if pd.notna(r1130) else np.nan,
        "r1345": round(r1345, 2) if pd.notna(r1345) else np.nan,
        "cl": round(r["cl_ret"], 2), "rturn": round(r["real_turn"], 1),
        "core3": f_core,
        "t1_hi": round(t1_hi, 2) if pd.notna(t1_hi) else np.nan,
        "t1_cl": round(t1_cl, 2) if pd.notna(t1_cl) else np.nan,
        "t1_zt": t1_zt,
    })

df = pd.DataFrame(rows)
print(f"=== ALL PURE 4B BREAK-BOARD (2026-10-15..12-08) n={len(df)} ===")
print(df.to_string(index=False))

for label, dsub in [("No turn cut (op<5, hi<9.5)", df[(df["op"] < 5) & (df["hi"] < 9.5)]), ("CORE3 (op<5, hi<9.5, rturn>=40)", df[df["core3"]])]:
    print(f"\n--- {label} (n={len(dsub)}) ---")
    for grp, m in [
        ("13:45绿 & 收盘绿", (dsub["r1345"] < 0) & (dsub["cl"] < 0)),
        ("13:45绿 & 收盘红", (dsub["r1345"] < 0) & (dsub["cl"] >= 0)),
        ("13:45红 & 收盘绿", (dsub["r1345"] >= 0) & (dsub["cl"] < 0)),
        ("13:45红 & 收盘红", (dsub["r1345"] >= 0) & (dsub["cl"] >= 0)),
        ("汇总: 13:45绿", dsub["r1345"] < 0),
        ("汇总: 13:45红", dsub["r1345"] >= 0),
        ("汇总: 收盘绿", dsub["cl"] < 0),
        ("汇总: 收盘红", dsub["cl"] >= 0),
    ]:
        s = dsub[m]
        if len(s) == 0:
            print(f"  {grp:18s}: n=0")
        else:
            mc, mh = s["t1_cl"].mean(), s["t1_hi"].mean()
            wr, zt = (s["t1_cl"] > 0).mean() * 100, s["t1_zt"].mean() * 100
            nms = list(s["name"])
            print(f"  {grp:18s}: n={len(s):2d} | T+1收均={mc:+6.2f}% | T+1高均={mh:+6.2f}% | 胜率={wr:5.1f}% | 涨停率={zt:4.1f}% | {nms}")

sub2 = sfc[
    (sfc["date"] >= "2025-01-01") & (sfc["date"] <= "2026-12-07") &
    (sfc["code6"].str.startswith(("00", "60"))) & (~sfc["is_st"]) &
    (sfc["prev_streak"] == 4) & (~sfc["is_zt"]) & (~sfc["is_dt"]) &
    (sfc["zdjk_active"] == 0) & (sfc["halt_10d"] == 0)
].copy()
sub2["hi_ret"] = (sub2["high"] / sub2["pre_close"] - 1.0) * 100.0
sub2["op_ret"] = sub2["open_ret"] * 100.0
sub2["cl_ret"] = sub2["ret"] * 100.0
sub2["real_turn"] = sub2["amt_yi"] / sub2["real_free_mcap_yi"].replace(0, np.nan) * 100.0
sub2["t1_cl"] = (sub2["next_close"] / sub2["close"] - 1.0) * 100.0
sub2["t1_hi"] = (sub2["next_high"] / sub2["close"] - 1.0) * 100.0
c2 = sub2[(sub2["op_ret"] < 5.0) & (sub2["hi_ret"] < 9.5) & (sub2["real_turn"] >= 40.0)]
print(f"\n=== 2025-2026 FULL DAILY CORE3 (n={len(c2)}): 收盘绿 vs 收盘红 ===")
for lbl, m in [("收盘绿(<0)", c2["cl_ret"] < 0), ("收盘红(>=0)", c2["cl_ret"] >= 0), ("收盘微红(0..+5%)", (c2["cl_ret"] >= 0) & (c2["cl_ret"] < 5)), ("收盘大红(>=+5%)", c2["cl_ret"] >= 5)]:
    s = c2[m]
    if len(s):
        mc, mh = s["t1_cl"].mean(), s["t1_hi"].mean()
        wr, zt = (s["t1_cl"] > 0).mean() * 100, s["next_is_zt"].mean() * 100
        print(f"  {lbl:16s}: n={len(s):3d} | T+1收均={mc:+6.2f}% | T+1高均={mh:+6.2f}% | 胜率={wr:5.1f}% | 涨停率={zt:4.1f}%")
