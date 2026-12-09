#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full 5.8Y (2021-2026) audit of L4.8 threshold (80..120) & within-day #1 vs all passed pool."""
from __future__ import annotations
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd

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

# Compute exact L4.8_S5_HNVETO_NOBT score on all rows
bun = {k: df[k].to_numpy() for k in ("zsxq_win", "gap_any", "cnt30_any", "lhb_cnt60", "lhb_inst_cnt60", "zt_cnt_60d", "brok_gap", "brok_n_orgs_90d", "brok_cnt90", "fc_full", "pm_nh")}
sc48 = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", df["sc0"].to_numpy(np.float64), df["branch"].to_numpy(), bun, p_hot=0.0)
# Apply PB holder-num veto (>=10%)
m_pb95 = (df["branch"].to_numpy() == "PB") & (sc48 >= 95.0)
idx_pb = np.flatnonzero(m_pb95).astype(np.int32)
if len(idx_pb):
    hn = apl2.attach_holder_num_pit(df["ds"].to_numpy(), df["c6"].to_numpy(), idx_pb, "2026-12-08")
    no_ipo = (hn["hn_pre_num"][idx_pb] >= 100.0) & (df["listed_days"].to_numpy(np.float32)[idx_pb] >= 120.0)
    veto = no_ipo & np.isfinite(hn["hn_chg_pct"][idx_pb]) & (hn["hn_chg_pct"][idx_pb] >= 10.0)
    sc48[idx_pb[veto]] = -1e9
df["sc48"] = sc48

# Filter to buyable & sweet-zone candidates (same entry gate as live)
buy = df[(df["buy_ok"] == True) & (df["gap_ok"] == True) & (df["sc48"] > -1e8)].copy()
buy["is_26"] = buy["ds"] >= "2026-01-01"

print("=== 1. 过去5.8年全市场【每日过线 (>=95) 股票数分布】 ===")
p95_all = df[df["sc48"] >= 95.0]
all_td = sorted(df["ds"].unique())
cnt_by_d = p95_all.groupby("ds").size().reindex(all_td, fill_value=0)
for tag, sub_c in [("ALL 2021-2026", cnt_by_d), ("DEV 2021-2025", cnt_by_d[cnt_by_d.index < "2026-01-01"]), ("2026 OOS", cnt_by_d[cnt_by_d.index >= "2026-01-01"])]:
    nz = sub_c[sub_c > 0]
    print(f"  {tag:<14}: 总交易日={len(sub_c):4d} | 有过线日={len(nz):3d} ({len(nz)/len(sub_c)*100:4.1f}%) | 空仓日={(sub_c==0).sum():4d} | 过线日均={nz.mean():4.1f}只 中位={nz.median():4.1f}只 | 1-3只={( (nz>=1)&(nz<=3) ).sum()}日, 4-10只={((nz>=4)&(nz<=10)).sum()}日, 11-30只={((nz>=11)&(nz<=30)).sum()}日, >30只={(nz>30).sum()}日")

print("\n=== 2. 分数段边际收益（检验 95 分线是太松还是太严，全部甜区可买候选） ===")
bands = [(75,85,"75-85"),(85,90,"85-90"),(90,95,"90-95"),(95,100,"95-100"),(100,105,"100-105"),(105,110,"105-110"),(110,120,"110-120"),(120,999,">=120")]
for lo, hi, nm in bands:
    g = buy[(buy["sc48"] >= lo) & (buy["sc48"] < hi)]
    gd, go = g[~g["is_26"]], g[g["is_26"]]
    print(f"  {nm:<8} | ALL N={len(g):5d} L47={g['ret_l47'].mean()*100:+6.2f}% ex300={g['ex300_l47'].mean()*100:+6.2f}% WR={(g['ret_l47']>0).mean()*100:4.1f}% | DEV({len(gd):5d})={gd['ret_l47'].mean()*100 if len(gd) else np.nan:+6.2f}% | 2026({len(go):4d})={go['ret_l47'].mean()*100 if len(go) else np.nan:+6.2f}% (ex300={go['ex300_l47'].mean()*100 if len(go) else np.nan:+5.2f}%)")

print("\n=== 3. 不同过线阈值下【每日第1名(按L4.8 tier+score排序)】等权表现 ===")
for thr in [80, 85, 90, 95, 100, 105, 110, 115, 120]:
    sub = buy[buy["sc48"] >= thr].sort_values(["ds", "tier", "sc48", "c6"], ascending=[True, False, False, True])
    t1 = sub.groupby("ds", sort=False).first().reset_index()
    td, to = t1[~t1["is_26"]], t1[t1["is_26"]]
    print(f"  thr>={thr:<3} | 触发日={len(t1):4d} (DEV {len(td):3d}, 26 {len(to):3d}) | ALL #1={t1['ret_l47'].mean()*100:+6.2f}% ex300={t1['ex300_l47'].mean()*100:+6.2f}% WR={(t1['ret_l47']>0).mean()*100:4.1f}% | DEV={td['ret_l47'].mean()*100:+6.2f}% | 2026={to['ret_l47'].mean()*100 if len(to) else np.nan:+6.2f}% (ex300={to['ex300_l47'].mean()*100 if len(to) else np.nan:+5.2f}%)")

print("\n=== 4. 核心检验：所有过线日 (>=95, 可买) 内部【第1名 vs 同日其他名次 & 同日池均值】 ===")
p95 = buy[buy["sc48"] >= 95.0].sort_values(["ds", "tier", "sc48", "c6"], ascending=[True, False, False, True]).copy()
p95["buy_rk"] = p95.groupby("ds").cumcount() + 1
p95["n_buy"] = p95.groupby("ds")["c6"].transform("count")

day_stats = []
for ds, g in p95.groupby("ds", sort=True):
    n = len(g)
    r1 = float(g.iloc[0]["ret_l47"]) * 100.0
    e1 = float(g.iloc[0]["ex300_l47"]) * 100.0
    rm = float(g["ret_l47"].mean()) * 100.0
    rmed = float(g["ret_l47"].median()) * 100.0
    em = float(g["ex300_l47"].mean()) * 100.0
    rets = g["ret_l47"].to_numpy() * 100.0
    pct_beat = float((rets < r1 - 1e-9).sum() / max(n - 1, 1) * 100.0) if n > 1 else np.nan
    day_stats.append((ds, ds >= "2026-01-01", str(g.iloc[0]["branch"]), n, r1, rm, rmed, r1 - rm, e1, em, pct_beat))
ds_df = pd.DataFrame(day_stats, columns=["ds", "is_26", "br1", "n_buy", "r1", "rm", "rmed", "spread", "e1", "em", "pct_beat"])

for tag, m in [
    ("ALL 多票日(n_buy>=2)", ds_df["n_buy"] >= 2),
    ("DEV 多票日(n_buy>=2)", (~ds_df["is_26"]) & (ds_df["n_buy"] >= 2)),
    ("2026 多票日(n_buy>=2)", ds_df["is_26"] & (ds_df["n_buy"] >= 2)),
    ("ALL 大池日(n_buy>=5)", ds_df["n_buy"] >= 5),
    ("2026 大池日(n_buy>=5)", ds_df["is_26"] & (ds_df["n_buy"] >= 5)),
    ("ALL 超大池日(n_buy>=10)", ds_df["n_buy"] >= 10),
    ("2026 超大池日(n_buy>=10)", ds_df["is_26"] & (ds_df["n_buy"] >= 10)),
    ("POL 多票日(n_buy>=2)", (ds_df["br1"] == "POL") & (ds_df["n_buy"] >= 2)),
    ("非POL 多票日(n_buy>=2)", (ds_df["br1"] != "POL") & (ds_df["n_buy"] >= 2)),
]:
    s = ds_df[m]
    if len(s) == 0: continue
    print(f"  {tag:<24} 日数={len(s):3d} | #1均={s['r1'].mean():+6.2f}% | 同日池均={s['rm'].mean():+6.2f}% | 同日池中位={s['rmed'].mean():+6.2f}% | #1超池均={s['spread'].mean():+6.2f}% | #1胜池均={(s['spread']>0).mean()*100:4.1f}% | 击败同日={s['pct_beat'].mean():4.1f}%")

print("\n=== 5. 过线日内部【按名次分档】收益单调性 (仅统计 n_buy >= 5 的大池日) ===")
big_p95 = p95[p95["n_buy"] >= 5].copy()
big_p95["rk_bkt"] = np.where(big_p95["buy_rk"] == 1, "1_第1名",
                    np.where(big_p95["buy_rk"] == 2, "2_第2名",
                    np.where(big_p95["buy_rk"] == 3, "3_第3名",
                    np.where(big_p95["buy_rk"] <= 5, "4_第4至5名",
                    np.where(big_p95["buy_rk"] <= 10, "5_第6至10名", "6_第11名及以后")))))
for sp_nm, sp_m in [("ALL(21-26)", pd.Series(True, index=big_p95.index)), ("DEV(21-25)", ~big_p95["is_26"]), ("2026 OOS", big_p95["is_26"])]:
    print(f"  [{sp_nm}]")
    sub = big_p95[sp_m]
    for k, g in sub.groupby("rk_bkt"):
        print(f"    {k:<14} N={len(g):4d} | L47={g['ret_l47'].mean()*100:+6.2f}% | 中位={g['ret_l47'].median()*100:+6.2f}% | ex300={g['ex300_l47'].mean()*100:+6.2f}% | WR={(g['ret_l47']>0).mean()*100:4.1f}%")
