#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""finish_dragon_audit_6m.py — Deep verification of 1to2/2to3/3to4/20cm miss reasons & base rates."""
from __future__ import annotations
import os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_dragon_lifecycle_6m_20261210"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache"
LO_DT, HI_DT = "2026-06-01", "2026-12-03"

txt = Path("/Users/huaichuaibeimeng/.gemini/antigravity/brain/05cd5d74-51d9-4909-ae24-4391f01374e1/.system_generated/steps/23821/output.txt").read_text(encoding="utf-8")
i0, i1 = txt.find(">>> 603221"), txt.find(">>> 603137")
print("=== TOP 3 DRAGONS LIFECYCLE ===")
print(txt[i0:i1])

dragons = pd.read_csv(OUT / "dragons_6m_universe.csv", dtype={"code6": str})
dragons["code6"] = dragons["code6"].str.zfill(6)
d_set = set(dragons["code6"])
a_set = set(dragons[dragons["arch"] == "A_10cm连板高标(>=5板)"]["code6"])

# Check how many of the 55 >=5B dragons were buyable during B1->B5 vs pure yizi
sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date","code6","mkt","open_ret","is_zt","is_yizi","streak"])
sfc["date"] = sfc["date"].astype(str).str[:10]; sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
sa = sfc[(sfc["date"] >= LO_DT) & (sfc["date"] <= HI_DT) & sfc["code6"].isin(a_set)]
yz_only = 0
for c6, g in sa.groupby("code6"):
    b25 = g[(g["streak"] >= 2) & (g["streak"] <= 5)]
    if len(b25) > 0 and (b25["is_yizi"] & b25["is_zt"]).all():
        yz_only += 1
print(f"55只>=5板高标中，2至5板全程一字顶死不可买的数量: {yz_only} / {len(a_set)}")

# 1to2 common_ok breakdown
d12 = pickle.load(open(W2A / "w2a_1to2_data.pkl", "rb"))
h = d12["df_h"].copy(); h["bd"] = h["d2_dt"].astype(str).str[:10]; h["c6"] = h["c6"].astype(str).str.zfill(6)
h6 = h[(h["bd"] >= LO_DT) & (h["bd"] <= HI_DT)]
hd, hnd = h6[h6["c6"].isin(d_set)], h6[~h6["c6"].isin(d_set)]
print("\n=== 1to2 common_ok 细拆 ===")
for col in ["pass_l1", "pass_l2", "pass_l3", "pass_nd", "pass_ac", "is_buyable_open", "pur_all_flag", "struct_blk_flag", "common_ok"]:
    if col in h6.columns:
        print(f"  {col:18s}: 牛股True%={hd[col].astype(bool).mean()*100:5.1f}% | 非牛股True%={hnd[col].astype(bool).mean()*100:5.1f}%")
ok_d = hd[hd["common_ok"].astype(bool) & hd["open_in_win"].astype(bool)]
ok_nd = hnd[hnd["common_ok"].astype(bool) & hnd["open_in_win"].astype(bool)]
md_sc, mnd_sc = ok_d["score_active"].mean(), ok_nd["score_active"].mean()
print(f"  1to2 进窗过硬门: 牛股={len(ok_d)}(均分={md_sc:.1f}) vs 非牛股={len(ok_nd)}(均分={mnd_sc:.1f})")
diffs = [(fc, round(float(ok_d[fc].fillna(0).mean()), 1), round(float(ok_nd[fc].fillna(0).mean()), 1), round(float(ok_d[fc].fillna(0).mean() - ok_nd[fc].fillna(0).mean()), 1))
         for fc in h6.columns if fc.startswith("f_") and pd.api.types.is_numeric_dtype(h6[fc])]
diffs.sort(key=lambda x: x[3])
print("  1to2 牛股得分更低(疑似扣重?)前6项:", diffs[:6])
print("  1to2 牛股得分更高(识别正确!)前6项:", diffs[-6:][::-1])

# 3to4 S4.4 post-T17 check
d34 = pickle.load(open(W2A / "w2a_3to4_data.pkl", "rb"))
df3 = d34["df_all"].copy(); df3["bd"] = df3["dt"].astype(str).str[:10]; df3["c6"] = df3["c6"].astype(str).str.zfill(6)
df3["sc_s44"] = df3["base_sc"] - df3["f_T17_to_out"].fillna(0.0)
df3_6 = df3[(df3["bd"] >= LO_DT) & (df3["bd"] <= HI_DT) & df3["can_buy"].astype(bool) & df3["bmask"].astype(bool)]
n3d = int(df3_6["c6"].isin(d_set).sum())
print(f"\n=== 3to4 半年可买过硬门 (n={len(df3_6)}, 牛股={n3d}) ===")
print("  S4.3过线:", int((df3_6["base_sc"] >= 90).sum()), "(牛股:", int(((df3_6["base_sc"] >= 90) & df3_6["c6"].isin(d_set)).sum()),
      ") | S4.4去T17过线:", int((df3_6["sc_s44"] >= 90).sum()), "(牛股:", int(((df3_6["sc_s44"] >= 90) & df3_6["c6"].isin(d_set)).sum()), ")")
for r in df3_6.sort_values("bd").itertuples(index=False):
    isd = "牛" if r.c6 in d_set else "非"
    print(f"  {r.bd} {r.c6} [{isd}] S43={r.base_sc:.0f} S44={r.sc_s44:.0f} T11_reg={r.f_T11_ex_reg:.0f} T17_to={r.f_T17_to_out:.0f} ret80={r.net_ret_080*100:+.1f}%")

# 2to3 & 20cm high-open base rates (healthy risk-control trade-off vs real miss!)
fm = pd.read_parquet(SIM / "backtests_astock/rd_pre_board_washout_20261210/fullmarket_pre_b1_washout.parquet")
print("\n=== 2to3 & 20cm_1进2 开盘分档全市场真实赔率 (验证是不是健康代价!) ===")
for gnm, wins in [
    ("10cm_2进3", [("低平开[-6.5%,+2.5%](现役窗)", lambda s: s["open_ret"].between(-0.065, 0.025)), ("中高开(+2.5%,+6.5%]", lambda s: (s["open_ret"] > 0.025) & (s["open_ret"] <= 0.065)), ("极高开(+6.5%,+9.5%)", lambda s: (s["open_ret"] > 0.065) & (s["open_ret"] < 0.095))]),
    ("20cm_1进2", [("深低开[-10%,-3%](L4窗)", lambda s: s["open_ret"].between(-0.10, -0.03)), ("平小低(-3%,+2%](L1窗)", lambda s: (s["open_ret"] > -0.03) & (s["open_ret"] <= 0.02)), ("中高开(+2%,+10%]", lambda s: (s["open_ret"] > 0.02) & (s["open_ret"] <= 0.10)), ("极高开(+10%,+19.5%)", lambda s: (s["open_ret"] > 0.10) & (s["open_ret"] < 0.195))]),
]:
    mg = fm[fm["grp"] == gnm]
    for ep, em in [("5Y", pd.Series(True, index=mg.index)), ("半年26.06+", mg["buy_date"] >= LO_DT)]:
        s = mg[em]
        for lbl, fn in wins:
            x = s[fn(s)]
            if x.empty: continue
            g = x.groupby("buy_date")["net_ret"].mean() * 100
            r = x["net_ret"].to_numpy() * 100
            print(f"  {gnm}|{ep:8s}|{lbl:24s}: n={len(x):4d} wr={(r>0).mean()*100:4.1f}% dew={g.mean():+5.2f}% bl7={(r<=-7).mean()*100:4.1f}%")
