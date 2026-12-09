#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Test Q3: Correlation between daily passed count (n_pass) and realized L4.8 return (ALL, DEV, ex-924, 2026 OOS, POL vs non-POL)."""
from __future__ import annotations
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
D1 = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
D2 = ROOT / "sim-portfolio/backtests_astock2/l47_new_attention_3src_20261209"
for p in (str(D1), str(D2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import stage2_schemes as s2s
import attention_pit_lib as apl2

df = pd.read_parquet(D1 / "cand_attention_f5a.parquet")
df["ds"] = df["date"].astype(str).str[:10]
df["c6"] = df["code6"].astype(str).str.zfill(6)

bun = {k: df[k].to_numpy() for k in ("zsxq_win", "gap_any", "cnt30_any", "lhb_cnt60", "lhb_inst_cnt60", "zt_cnt_60d", "brok_gap", "brok_n_orgs_90d", "brok_cnt90", "fc_full", "pm_nh")}
sc48 = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", df["sc0"].to_numpy(np.float64), df["branch"].to_numpy(), bun, p_hot=0.0)
m_pb95 = (df["branch"].to_numpy() == "PB") & (sc48 >= 95.0)
idx_pb = np.flatnonzero(m_pb95).astype(np.int32)
if len(idx_pb):
    hn = apl2.attach_holder_num_pit(df["ds"].to_numpy(), df["c6"].to_numpy(), idx_pb, "2026-12-08")
    no_ipo = (hn["hn_pre_num"][idx_pb] >= 100.0) & (df["listed_days"].to_numpy(np.float32)[idx_pb] >= 120.0)
    veto = no_ipo & np.isfinite(hn["hn_chg_pct"][idx_pb]) & (hn["hn_chg_pct"][idx_pb] >= 10.0)
    sc48[idx_pb[veto]] = -1e9
df["sc48"] = sc48

# Daily total passed count (EOD >= 95, before next-day open gap filter — strictly known at T close!)
p95_eod = df[df["sc48"] >= 95.0]
n_pass_map = p95_eod.groupby("ds").size().to_dict()

# Buyable passed stocks
buy95 = df[(df["sc48"] >= 95.0) & (df["buy_ok"] == True) & (df["gap_ok"] == True)].sort_values(
    ["ds", "tier", "sc48", "c6"], ascending=[True, False, False, True]
).copy()
buy95["n_pass_eod"] = buy95["ds"].map(n_pass_map).astype(int)

day_recs = []
for ds, g in buy95.groupby("ds", sort=True):
    n_eod = int(g.iloc[0]["n_pass_eod"])
    n_buy = len(g)
    r1 = float(g.iloc[0]["ret_l47"]) * 100.0
    e1 = float(g.iloc[0]["ex300_l47"]) * 100.0
    rm = float(g["ret_l47"].mean()) * 100.0
    em = float(g["ex300_l47"].mean()) * 100.0
    br1 = str(g.iloc[0]["branch"])
    is_924 = bool(("2024-09-20" <= ds <= "2024-10-10"))
    day_recs.append((ds, ds >= "2026-01-01", is_924, br1, n_eod, n_buy, r1, e1, rm, em))

dd = pd.DataFrame(day_recs, columns=["ds", "is_26", "is_924", "br1", "n_eod", "n_buy", "r1", "e1", "rm", "em"])

def bkt(n):
    if n == 1: return "1_仅1只"
    if n <= 3: return "2_2至3只"
    if n <= 10: return "3_4至10只"
    if n <= 30: return "4_11至30只"
    return "5_>30只"
dd["bkt"] = [bkt(x) for x in dd["n_eod"]]

print("=== A. 过线数(n_pass_eod) 与 #1收益 / 同日池均收益 相关性检验 ===")
for tag, m in [
    ("ALL 2021-2026", pd.Series(True, index=dd.index)),
    ("ALL 剔924救市", ~dd["is_924"]),
    ("DEV 2021-2025", ~dd["is_26"]),
    ("DEV 剔924救市", (~dd["is_26"]) & (~dd["is_924"])),
    ("2026 OOS", dd["is_26"]),
    ("仅POL(全期)", dd["br1"] == "POL"),
    ("仅POL(剔924)", (dd["br1"] == "POL") & (~dd["is_924"])),
    ("仅POL(2026)", (dd["br1"] == "POL") & dd["is_26"]),
    ("非POL(全期)", dd["br1"] != "POL"),
    ("非POL(2026)", (dd["br1"] != "POL") & dd["is_26"]),
]:
    s = dd[m]
    if len(s) < 10: continue
    sr1, sp1 = spearmanr(s["n_eod"], s["r1"])
    sre, spe = spearmanr(s["n_eod"], s["e1"])
    srm, spm = spearmanr(s["n_eod"], s["rm"])
    pr1, pp1 = pearsonr(np.log1p(s["n_eod"]), s["r1"])
    print(f"  {tag:<16} N={len(s):3d} | Spearman(#1,n)={sr1:+.3f}(p={sp1:.3f}) | Spearman(#1超额,n)={sre:+.3f}(p={spe:.3f}) | Spearman(池均,n)={srm:+.3f}(p={spm:.3f}) | Pearson(logN,#1)={pr1:+.3f}")

print("\n=== B. 按【当日收盘过线数】5档拆分：#1收益 vs 同日池均收益 ===")
for tag, m in [
    ("ALL(2021-2026)", pd.Series(True, index=dd.index)),
    ("DEV剔924(21-25)", (~dd["is_26"]) & (~dd["is_924"])),
    ("2026 OOS", dd["is_26"]),
    ("仅POL(剔924)", (dd["br1"] == "POL") & (~dd["is_924"])),
    ("仅非POL(全期)", dd["br1"] != "POL"),
]:
    print(f"  [{tag}]")
    sub = dd[m]
    for k in ["1_仅1只", "2_2至3只", "3_4至10只", "4_11至30只", "5_>30只"]:
        g = sub[sub["bkt"] == k]
        if len(g) == 0: continue
        print(f"    {k:<10} 日数={len(g):3d} | #1均={g['r1'].mean():+6.2f}% (中位={g['r1'].median():+5.2f}%, WR={(g['r1']>0).mean()*100:4.1f}%) | #1超300={g['e1'].mean():+6.2f}% | 同日池均={g['rm'].mean():+6.2f}%")

# Also check by year!
print("\n=== C. 分年份看 少量过线(1-3只) vs 中大量过线(>=4只) vs 大爆发(>=11只) ===")
dd["yr"] = dd["ds"].str[:4]
for yr, g in dd.groupby("yr"):
    g1 = g[g["n_eod"] <= 3]
    g2 = g[(g["n_eod"] >= 4) & (g["n_eod"] <= 10)]
    g3 = g[g["n_eod"] >= 11]
    s1 = f"{g1['r1'].mean():+5.2f}%({len(g1):2d}d)" if len(g1) else "NA"
    s2 = f"{g2['r1'].mean():+5.2f}%({len(g2):2d}d)" if len(g2) else "NA"
    s3 = f"{g3['r1'].mean():+5.2f}%({len(g3):2d}d)" if len(g3) else "NA"
    print(f"  {yr}: 1-3只={s1:<13} | 4-10只={s2:<13} | >=11只={s3:<13}")
