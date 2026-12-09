#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deep forensic audit of POL 30d block-trade (inst buyer): size%, discount%, inst vs non-inst, mcap confounding, and exact L4.8 contribution."""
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
OUT = ROOT / "sim-portfolio/backtests_astock2/pol_blocktrade_forensics_20261209"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(D2 / "cand_pool_f5a_att.parquet")
bt = pd.read_parquet(ROOT / "sim-portfolio/data/attention_pit/block_trade_pit_2021_2026.parquet")

# Filter to POL buyable PASS95 and SC85
pol = df[(df["branch"] == "POL") & (df["pass95"] == True) & (df["buy_ok"] == True) & (df["gap_ok"] == True)].copy()
pol["date_s"] = pol["date"].astype(str).str[:10]
pol["code6"] = pol["code6"].astype(str).str.zfill(6)
print(f"=== POL PASS95 BUYABLE N={len(pol)} (DEV={(pol['date_s']<'2026-01-01').sum()}, OOS26={(pol['date_s']>='2026-01-01').sum()}) ===")

# Attach detailed 30d block trade metrics (total amt, inst amt, non-inst amt, min premium_ratio)
bt["td"] = pd.to_datetime(bt["trade_date"]).map(pd.Timestamp.toordinal)
bt["c6"] = bt["code6"].astype(str).str.zfill(6)
bt_grp = {c: g.sort_values("td") for c, g in bt.groupby("c6")}

tot_amt, inst_amt, noninst_amt, inst_min_disc, all_min_disc, bt_any_cnt = [], [], [], [], [], []
for dt_s, c6 in zip(pol["date_s"], pol["code6"]):
    g = bt_grp.get(c6)
    if g is None:
        tot_amt.append(0.0); inst_amt.append(0.0); noninst_amt.append(0.0)
        inst_min_disc.append(np.nan); all_min_disc.append(np.nan); bt_any_cnt.append(0)
        continue
    d0 = pd.Timestamp(dt_s).toordinal()
    sub = g[(g["td"] <= d0) & (g["td"] >= d0 - 30)]
    if len(sub) == 0:
        tot_amt.append(0.0); inst_amt.append(0.0); noninst_amt.append(0.0)
        inst_min_disc.append(np.nan); all_min_disc.append(np.nan); bt_any_cnt.append(0)
        continue
    ta = float(sub["deal_amt_yuan"].sum()) / 1e8
    si = sub[sub["is_inst_buyer"] == True]
    ia = float(si["deal_amt_yuan"].sum()) / 1e8
    tot_amt.append(ta); inst_amt.append(ia); noninst_amt.append(ta - ia)
    inst_min_disc.append(float(si["premium_ratio"].min()) * 100.0 if len(si) else np.nan)
    all_min_disc.append(float(sub["premium_ratio"].min()) * 100.0)
    bt_any_cnt.append(len(sub))

pol["bt_tot_yi"] = tot_amt
pol["bt_inst_yi"] = inst_amt
pol["bt_noninst_yi"] = noninst_amt
pol["bt_inst_min_disc"] = inst_min_disc
pol["bt_all_min_disc"] = all_min_disc
pol["bt_any_cnt"] = bt_any_cnt
rfm = np.maximum(pol["rfm_yi"].fillna(pol["fmv_yi"]).fillna(50.0).to_numpy(), 1.0)
pol["bt_inst_rfm_pct"] = pol["bt_inst_yi"] / rfm * 100.0
pol["bt_tot_rfm_pct"] = pol["bt_tot_yi"] / rfm * 100.0
pol["bt_inst_amt_ratio"] = pol["bt_inst_yi"] / np.maximum(pol["amt20_yi"].fillna(5.0).to_numpy(), 0.5)

def show(title, grp_col, order=None):
    print(f"\n=== {title} ===")
    for sp_nm, sp_m in [("DEV(21-25)", pol["date_s"] < "2026-01-01"), ("OOS(2026)", pol["date_s"] >= "2026-01-01"), ("ALL(21-26)", pd.Series(True, index=pol.index))]:
        sub = pol[sp_m]
        keys = order if order else sorted(sub[grp_col].dropna().unique())
        print(f"  [{sp_nm}]")
        for k in keys:
            g = sub[sub[grp_col] == k]
            if len(g) == 0: continue
            print(f"    {str(k):<22} N={len(g):4d} | L47={g['ret_l47'].mean()*100:+6.2f}% | ex300={g['ex300_l47'].mean()*100:+6.2f}% | WR={(g['ret_l47']>0).mean()*100:5.1f}% | med_rfm={g['rfm_yi'].median():5.0f}亿")

# 1. No block trade vs Non-inst only vs Inst buyer
pol["bt_type"] = np.where(pol["bt_inst_yi"] > 0, "3_机构买方大宗", np.where(pol["bt_tot_yi"] > 0, "2_仅非机构大宗", "1_近30日无大宗"))
show("1. 有无大宗 & 机构 vs 非机构买方", "bt_type", ["1_近30日无大宗", "2_仅非机构大宗", "3_机构买方大宗"])

# 2. Inst buyer block trade size as % of real free mcap
def bkt_sz(x):
    if x <= 0: return "0_无机构大宗"
    if x < 0.1: return "1_极微(<0.1%真流)"
    if x < 0.3: return "2_小额(0.1-0.3%)"
    if x < 1.0: return "3_中等(0.3-1.0%)"
    return "4_大额(>=1.0%真流)"
pol["sz_bkt"] = [bkt_sz(x) for x in pol["bt_inst_rfm_pct"]]
show("2. 机构大宗金额占真实流通市值百分比分档", "sz_bkt", ["0_无机构大宗", "1_极微(<0.1%真流)", "2_小额(0.1-0.3%)", "3_中等(0.3-1.0%)", "4_大额(>=1.0%真流)"])

# 3. Inst buyer discount buckets
def bkt_disc(row):
    if row["bt_inst_yi"] <= 0: return "0_无机构大宗"
    d = row["bt_inst_min_disc"]
    if d >= -1.0: return "1_平价或溢价(>=-1%)"
    if d >= -5.0: return "2_温和折价(-1至-5%)"
    if d >= -10.0: return "3_中深折价(-5至-10%)"
    return "4_极深折价(<-10%)"
pol["disc_bkt"] = pol.apply(bkt_disc, axis=1)
show("3. 机构大宗折价率分档", "disc_bkt", ["0_无机构大宗", "1_平价或溢价(>=-1%)", "2_温和折价(-1至-5%)", "3_中深折价(-5至-10%)", "4_极深折价(<-10%)"])

# 4. Control for Market Cap confounding! (Split rfm < 150亿 vs >= 150亿)
pol["mcap_x_bt"] = np.where(pol["rfm_yi"] < 150, "中小真流(<150亿)", "大真流(>=150亿)") + " | " + np.where(pol["bt_inst_yi"] > 0, "有机构大宗", "无机构大宗")
show("4. 控市值混杂检验（同市值档对比有无机构大宗）", "mcap_x_bt")

# 5. Same-day within-POL paired comparison
same_days = []
for dt, g in pol.groupby("date_s"):
    y = g[g["bt_inst_yi"] > 0]
    n = g[g["bt_inst_yi"] <= 0]
    if len(y) > 0 and len(n) > 0:
        same_days.append((dt, len(y), len(n), y["ret_l47"].mean()*100, n["ret_l47"].mean()*100, y["rfm_yi"].median(), n["rfm_yi"].median()))
sd = pd.DataFrame(same_days, columns=["date", "ny", "nn", "y_ret", "n_ret", "y_rfm", "n_rfm"])
print(f"\n=== 5. 同日 POL 内部配对 (N_DAYS={len(sd)}) ===")
for tag, m in [("ALL", pd.Series(True, index=sd.index)), ("DEV", sd["date"]<"2026-01-01"), ("OOS26", sd["date"]>="2026-01-01")]:
    s = sd[m]
    print(f"  [{tag:<5}] days={len(s):2d} | 有机构大宗={s['y_ret'].mean():+6.2f}% vs 无={s['n_ret'].mean():+6.2f}% | 无胜={(s['n_ret']>s['y_ret']).sum()}/{len(s)} | 中位真流: 有={s['y_rfm'].median():.0f}亿 vs 无={s['n_rfm'].median():.0f}亿")

# 6. Check top examples of inst block trade stocks in POL
print("\n=== 6. POL 里带机构大宗的代表股抽样 (2025-2026) ===")
samp = pol[(pol["bt_inst_yi"] > 0) & (pol["date_s"] >= "2025-01-01")].sort_values(["date_s", "sc0"], ascending=[False, False]).head(12)
print(samp[["date_s", "code6", "name", "sc0", "rfm_yi", "bt_inst_yi", "bt_inst_rfm_pct", "bt_inst_min_disc", "ret_l47"]].to_string(index=False))
