#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deep audit of: (1) #2/#3/#4/#5 & fallthrough performance, (2) POL n==1 significance, (3) non-POL <=3 branch-confounding check."""
from __future__ import annotations
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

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

p95_eod = df[df["sc48"] >= 95.0].sort_values(["ds", "tier", "sc48", "c6"], ascending=[True, False, False, True]).copy()
p95_eod["eod_rk"] = p95_eod.groupby("ds").cumcount() + 1
n_eod_map = p95_eod.groupby("ds").size().to_dict()
br_eod_map = p95_eod.groupby(["ds", "branch"]).size().to_dict()

buy95 = p95_eod[(p95_eod["buy_ok"] == True) & (p95_eod["gap_ok"] == True)].copy()
buy95["buy_rk"] = buy95.groupby("ds").cumcount() + 1
buy95["n_buy"] = buy95.groupby("ds")["c6"].transform("count")
buy95["n_eod"] = buy95["ds"].map(n_eod_map).astype(int)
buy95["n_same_br"] = [br_eod_map.get((d, b), 0) for d, b in zip(buy95["ds"], buy95["branch"])]
buy95["is_26"] = buy95["ds"] >= "2026-01-01"

print("=== 1. 同日配对严格比较: #1 vs #2 vs #3 vs #4 vs #5 (控制完全相同的交易日!) ===")
for label, min_n, m_extra in [
    ("ALL (n_buy>=2, 比较#1 vs #2)", 2, pd.Series(True, index=buy95.index)),
    ("2026 (n_buy>=2, 比较#1 vs #2)", 2, buy95["is_26"]),
    ("ALL (n_buy>=3, 比较#1/#2/#3)", 3, pd.Series(True, index=buy95.index)),
    ("2026 (n_buy>=3, 比较#1/#2/#3)", 3, buy95["is_26"]),
    ("ALL (n_buy>=5, 比较#1..#5)", 5, pd.Series(True, index=buy95.index)),
    ("2026 (n_buy>=5, 比较#1..#5)", 5, buy95["is_26"]),
    ("POL (n_buy>=3, 比较#1/#2/#3)", 3, buy95["branch"] == "POL"),
    ("非POL (n_buy>=3, 比较#1/#2/#3)", 3, buy95["branch"] != "POL"),
]:
    sub = buy95[m_extra & (buy95["n_buy"] >= min_n)]
    n_days = sub["ds"].nunique()
    print(f"\n  [{label} | 日数={n_days}]")
    # Also compute same-day pool mean on these exact days
    pm = sub.groupby("ds")["ret_l47"].mean() * 100.0
    print(f"    同日池均  : 均={pm.mean():+6.2f}% | 中位={pm.median():+5.2f}%")
    max_k = min(min_n, 5)
    for k in range(1, max_k + 1):
        gk = sub[sub["buy_rk"] == k]
        # Paired win rate vs pool mean
        dk = gk.set_index("ds")["ret_l47"] * 100.0
        beat = (dk > pm.reindex(dk.index)).mean() * 100.0
        print(f"    第{k}名    : 均={dk.mean():+6.2f}% | 中位={dk.median():+5.2f}% | ex300={gk['ex300_l47'].mean()*100:+5.2f}% | WR={(dk>0).mean()*100:4.1f}% | 跑赢池均={beat:4.1f}%")
    if min_n >= 2:
        t2 = sub[sub["buy_rk"] <= 2].groupby("ds")["ret_l47"].mean() * 100.0
        print(f"    前2等权  : 均={t2.mean():+6.2f}% | 中位={t2.median():+5.2f}% | WR={(t2>0).mean()*100:4.1f}%")
    if min_n >= 3:
        t3 = sub[sub["buy_rk"] <= 3].groupby("ds")["ret_l47"].mean() * 100.0
        print(f"    前3等权  : 均={t3.mean():+6.2f}% | 中位={t3.median():+5.2f}% | WR={(t3>0).mean()*100:4.1f}%")

print("\n=== 2. 顺延买入检验: EOD #1直接甜区买入 vs EOD #1跳过后顺延买#2/#3+ ===")
t1_buy = buy95[buy95["buy_rk"] == 1].copy()
for tag, m in [("EOD #1 直接买(eod_rk==1)", t1_buy["eod_rk"] == 1), ("顺延买 EOD #2(eod_rk==2)", t1_buy["eod_rk"] == 2), ("顺延买 EOD #3+(eod_rk>=3)", t1_buy["eod_rk"] >= 3)]:
    g = t1_buy[m]
    gd, go = g[~g["is_26"]], g[g["is_26"]]
    print(f"  {tag:<26} ALL(N={len(g):3d})={g['ret_l47'].mean()*100:+6.2f}% (WR={(g['ret_l47']>0).mean()*100:4.1f}%) | DEV({len(gd):3d})={gd['ret_l47'].mean()*100:+5.2f}% | 2026({len(go):2d})={go['ret_l47'].mean()*100 if len(go) else np.nan:+5.2f}%")

print("\n=== 3. POL 仅1只孤苗 vs >=2只 统计显著性检验 (剔924) ===")
pol_d = t1_buy[(t1_buy["branch"] == "POL") & (~((t1_buy["ds"] >= "2024-09-20") & (t1_buy["ds"] <= "2024-10-10")))].copy()
g1 = pol_d[pol_d["n_eod"] == 1]["ret_l47"].to_numpy() * 100.0
g2 = pol_d[pol_d["n_eod"] >= 2]["ret_l47"].to_numpy() * 100.0
t_stat, t_p = ttest_ind(g1, g2, equal_var=False)
u_stat, u_p = mannwhitneyu(g1, g2, alternative="two-sided")
print(f"  POL 仅1只 (N={len(g1):2d}): 均={g1.mean():+6.2f}%, 中位={np.median(g1):+5.2f}%, WR={(g1>0).mean()*100:4.1f}%")
print(f"  POL >=2只 (N={len(g2):2d}): 均={g2.mean():+6.2f}%, 中位={np.median(g2):+5.2f}%, WR={(g2>0).mean()*100:4.1f}%")
print(f"  差异={g1.mean()-g2.mean():+6.2f}% | Welch t={t_stat:+.2f} (p={t_p:.4f}) | Mann-Whitney p={u_p:.4f}")
# Including 2026-12-01 (-2.02%) and 2026-12-03 (-7.30%)
g1_ext = np.append(g1, [-2.02, -7.30])
u_ext = mannwhitneyu(g1_ext, g2, alternative="two-sided").pvalue
t_ext = ttest_ind(g1_ext, g2, equal_var=False).pvalue
print(f"  含12-01/12-03两笔 (N={len(g1_ext)}): 均={g1_ext.mean():+6.2f}%, 中位={np.median(g1_ext):+5.2f}% | Welch p={t_ext:.4f} | MW p={u_ext:.4f}")

print("\n=== 4. 非POL <=3只最好？—— 分支混杂检验！(拆开 ROT / SG / PB / US 逐一核查!) ===")
nonpol = t1_buy[t1_buy["branch"] != "POL"].copy()
print("  [先看非POL n_eod<=3 vs >=4 里的分支构成!]")
for grp_nm, m in [("非POL n_eod<=3", nonpol["n_eod"] <= 3), ("非POL n_eod>=4", nonpol["n_eod"] >= 4)]:
    vc = nonpol[m]["branch"].value_counts().to_dict()
    print(f"    {grp_nm:<16} (N={m.sum():3d}): {vc}")

print("\n  [逐个分支内部对比: 当日总过线 n_eod<=3 vs >=4 (以及 同分支过线 n_same_br<=3 vs >=4)]")
for br in ["ROT", "SG", "PB", "US"]:
    gb = nonpol[nonpol["branch"] == br]
    a = gb[gb["n_eod"] <= 3]
    b = gb[gb["n_eod"] >= 4]
    if len(b) > 0:
        p_u = mannwhitneyu(a["ret_l47"], b["ret_l47"]).pvalue if (len(a) >= 3 and len(b) >= 3) else np.nan
        print(f"    {br:<3} 全池总过线: <=3只(N={len(a):3d})={a['ret_l47'].mean()*100:+6.2f}% (26:{a[a['is_26']]['ret_l47'].mean()*100 if a['is_26'].any() else np.nan:+5.2f}%, N26={a['is_26'].sum():2d}) | >=4只(N={len(b):2d})={b['ret_l47'].mean()*100:+6.2f}% (26:{b[b['is_26']]['ret_l47'].mean()*100 if b['is_26'].any() else np.nan:+5.2f}%, N26={b['is_26'].sum():2d}) | MW p={p_u:.3f}")
    else:
        print(f"    {br:<3} 全池总过线: <=3只(N={len(a):3d})={a['ret_l47'].mean()*100:+6.2f}% | >=4只(N=0)")
    # Also exact 1 / 2-3 / 4-10 / >=11 inside ROT
    if br == "ROT":
        print("    [ROT 细拆按当日总过线数]")
        for nm, rm in [("1只", gb["n_eod"]==1), ("2-3只", (gb["n_eod"]>=2)&(gb["n_eod"]<=3)), ("4-10只", (gb["n_eod"]>=4)&(gb["n_eod"]<=10)), (">=11只", gb["n_eod"]>=11)]:
            gg = gb[rm]
            if len(gg)==0: continue
            print(f"      ROT {nm:<6}: N={len(gg):2d} | 均={gg['ret_l47'].mean()*100:+6.2f}% | 中位={gg['ret_l47'].median()*100:+5.2f}% | ex300={gg['ex300_l47'].mean()*100:+5.2f}% | WR={(gg['ret_l47']>0).mean()*100:4.1f}%")
