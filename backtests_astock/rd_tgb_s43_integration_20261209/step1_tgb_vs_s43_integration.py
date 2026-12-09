#!/usr/bin/env python3
"""Evaluate Taoguba V3 KOL signals inside S4.3 framework: overlap, jurisdiction routing, empty-slot sim & anti-KOL veto."""
import os
import numpy as np
import pandas as pd

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
TGB = os.path.join(BASE, "backtests_astock/taoguba_kol_backtest_20261209")
OUT = os.path.join(BASE, "backtests_astock/rd_tgb_s43_integration_20261209")
os.makedirs(OUT, exist_ok=True)

CORE6 = ["玫瑰抓龙头", "翔宇研股", "朱雀路作手", "风一样的胖刺猬", "作手阿意", "偶特慢慢"]
CLEAN4 = ["玫瑰抓龙头", "翔宇研股", "朱雀路作手", "作手阿意"]
EXT_POS = CORE6 + ["杭城小七哥", "九凤盘龙", "酒馆老李"]
ANTI5 = ["米开朗基瑞", "南山游龙", "七板吃饭", "牧成雪", "延边刺客"]

sig = pd.read_parquet(os.path.join(TGB, "tgb_kol_signals_clean_v3.parquet"))
sig["c6"] = sig["c6"].astype(str).str.zfill(6)
sig["buy_d"] = sig["buy_d"].astype(str)
# Filter out unbuyable yizi open
trad = sig[~sig["is_yizi"].fillna(False)].copy()
print(f"Total TGB V3 rows: {len(sig)} | tradable (non-yizi): {len(trad)} | range: {trad.buy_d.min()}..{trad.buy_d.max()}")

# Load daily PIT bars for exact ZT-ride exit (80bps), jurisdiction classification & same-day peer baseline
sfc = pd.read_parquet(
    os.path.join(BASE, "data/feature_store/stock_flow_chip_pit.parquet"),
    columns=["date", "code6", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "ret_5d", "ret_20d", "amt_yi", "real_free_mcap_yi", "zdjk_active", "reg_letter_10d"],
)
sfc["date"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
sfc = sfc[sfc["date"] >= "2026-07-15"].sort_values(["code6", "date"]).reset_index(drop=True)
g = sfc.groupby("code6")
for k in (1, 2, 3, 4, 5):
    sfc[f"c_p{k}"] = g["close"].shift(-k)
    sfc[f"zt_p{k}"] = g["is_zt"].shift(-k)
    sfc[f"dt_p{k}"] = g["is_dt"].shift(-k)
sfc["sig_ret"] = g["ret"].shift(1)
sfc["sig_is_zt"] = g["is_zt"].shift(1)
sfc["sig_streak"] = g["streak"].shift(1)
sfc["sig_ret20"] = g["ret_20d"].shift(1)
sfc["sig_zdjk"] = g["zdjk_active"].shift(1)
sfc["sig_reglet"] = g["reg_letter_10d"].shift(1)

def classify(d):
    is20 = d["code6"].str.startswith(("30", "68"))
    is10 = d["code6"].str.startswith(("00", "60"))
    szt = d["sig_is_zt"].astype("boolean").fillna(False)
    conds = [
        is10 & (d["sig_streak"] == 1),
        is10 & (d["sig_streak"] >= 2),
        is20 & (szt | (d["sig_ret"] >= 0.10)),
        (~szt) & (d["sig_ret20"] >= 0.15),
        (~szt) & (d["sig_ret"] > 0.01) & (d["sig_ret20"] < 0.15),
        (~szt) & (d["sig_ret"] <= 0.01),
    ]
    labels = ["1_10cm首板", "2_10cm连板", "3_20cm涨停大阳", "4_非涨停趋势强势", "5_低位温和收阳", "6_前日收绿低吸"]
    return np.select(conds, labels, default="7_其他")

sfc["bucket"] = classify(sfc)

def zt_ride_80(row):
    op = row["open"]
    if not np.isfinite(op) or op <= 0:
        return np.nan
    if not row["is_zt"]:
        ex = row["c_p1"] if not row["dt_p1"] else row["c_p2"]
        return (ex / op - 1.0) - 0.008 if pd.notna(ex) else np.nan
    for k in (1, 2, 3, 4):
        if not row[f"zt_p{k}"]:
            ex = row[f"c_p{k}"] if not row[f"dt_p{k}"] else row.get(f"c_p{k+1}", row[f"c_p{k}"])
            return (ex / op - 1.0) - 0.008 if pd.notna(ex) else np.nan
    return (row["c_p4"] / op - 1.0) - 0.008 if pd.notna(row["c_p4"]) else np.nan

m = trad.merge(sfc, left_on=["buy_d", "c6"], right_on=["date", "code6"], how="inner")
m["r_ztride80"] = m.apply(zt_ride_80, axis=1)
m["r_d2_80"] = (m["c_p1"] / m["open"] - 1.0) - 0.008
m["r_d5_80"] = (m["c_p4"] / m["open"] - 1.0) - 0.008
m["gap_pct"] = m["open_ret"] * 100.0

# Peer same-day baseline
dates_set = set(m["buy_d"].unique())
mkt = sfc[sfc["date"].isin(dates_set) & (~sfc["is_yizi"].fillna(False)) & (~sfc["is_st"].fillna(False))].copy()
mkt["m_d2"] = (mkt["c_p1"] / mkt["open"] - 1.0) - 0.008
peer_d = mkt.groupby(["date", "bucket"])["m_d2"].mean().rename("peer_d2")
m = m.merge(peer_d, left_on=["buy_d", "bucket"], right_index=True, how="left")

# 1. Per-KOL ZT-ride 80bps & gap breakdown (ALL 9 positive + 5 anti)
print("\n=== 1. PER-KOL REALISTIC ZT-RIDE (80bps) & GAP BREAKDOWN ===")
for grp_name, klist in [("CORE6+EXT", EXT_POS), ("ANTI5", ANTI5)]:
    print(f"--- {grp_name} ---")
    for k in klist:
        s = m[m["kol"] == k]
        if len(s) == 0: continue
        # Day-equal-weight
        dew_zt = s.groupby("buy_d")["r_ztride80"].mean()
        dew_d2 = s.groupby("buy_d")["r_d2_80"].mean()
        s_lo = s[s["gap_pct"] <= 3.0]
        s_hi = s[s["gap_pct"] > 3.0]
        top_b = s["bucket"].value_counts().index[0]
        print(f"  {k:8s} | d={dew_zt.shape[0]:2d} n={len(s):2d} | ZTR80(dEW)={dew_zt.mean()*100:+6.2f}% (WR {(dew_zt>0).mean()*100:4.1f}%) | D2_80={dew_d2.mean()*100:+6.2f}% (vsPeer {(s.r_d2_80-s.peer_d2).mean()*100:+5.2f}pp) | gap<=3%({len(s_lo):2d}):{s_lo.r_ztride80.mean()*100 if len(s_lo) else 0:+5.2f}% | gap>3%({len(s_hi):2d}):{s_hi.r_ztride80.mean()*100 if len(s_hi) else 0:+5.2f}% | style={top_b}")

# 2. Core6 & Clean4 Jurisdiction breakdown + Multi-KOL consensus!
c6df = m[m["kol"].isin(CORE6)].copy()
c4df = m[m["kol"].isin(CLEAN4)].copy()
print("\n=== 2. CORE-6 JURISDICTION BREAKDOWN (80bps) ===")
for b, s in c6df.groupby("bucket"):
    print(f"  {b:14s} | n={len(s):3d} | ZTR80={s.r_ztride80.mean()*100:+5.2f}% (WR {(s.r_ztride80>0).mean()*100:4.1f}%) | D2_80={s.r_d2_80.mean()*100:+5.2f}% (vsPeer {(s.r_d2_80-s.peer_d2).mean()*100:+5.2f}pp) | D5_80={s.r_d5_80.mean()*100:+5.2f}%")

# Multi-KOL consensus within Core6+Ext & Core6
print("\n=== 3. MULTI-KOL CONSENSUS (same buy_d + c6) ===")
for lbl, dfx in [("CORE6", c6df), ("EXT_POS(9人)", m[m["kol"].isin(EXT_POS)])]:
    cnt = dfx.groupby(["buy_d", "c6"])["kol"].nunique().reset_index(name="n_kol")
    ded = dfx.drop_duplicates(["buy_d", "c6"]).merge(cnt, on=["buy_d", "c6"])
    for k in [1, 2]:
        s = ded[ded["n_kol"] == k] if k == 1 else ded[ded["n_kol"] >= 2]
        tag = "==1人" if k == 1 else ">=2人共振"
        if len(s):
            print(f"  {lbl:12s} {tag:8s} | n={len(s):3d} | gap={s.gap_pct.mean():+.2f}% | ZTR80={s.r_ztride80.mean()*100:+.2f}% (WR {(s.r_ztride80>0).mean()*100:.1f}%) | D2_80={s.r_d2_80.mean()*100:+.2f}%")

# 4. Overlap with S4.3 ALL-11 candidate pool (both is_pass=True & near-miss is_pass=False!)
u = pd.read_parquet(os.path.join(BASE, "backtests_astock/rd_s42_capital_attention_all11_20261209/unified_all11_attention_pit_full.parquet"))
u = u[(u["buy_date"] >= "2026-08-17") & (u["buy_date"] <= "2026-12-07") & (u["strategy"] != "s_fangong")].copy()
u["code6"] = u["code6"].astype(str).str.zfill(6)

# Check sets of (buy_d, c6) for CORE6, EXT_POS, ANTI5
s_core6 = set(zip(c6df["buy_d"], c6df["c6"]))
s_ext = set(zip(m[m["kol"].isin(EXT_POS)]["buy_d"], m[m["kol"].isin(EXT_POS)]["c6"]))
s_anti = set(zip(m[m["kol"].isin(ANTI5)]["buy_d"], m[m["kol"].isin(ANTI5)]["c6"]))

u["in_core6"] = [x in s_core6 for x in zip(u["buy_date"], u["code6"])]
u["in_ext"] = [x in s_ext for x in zip(u["buy_date"], u["code6"])]
u["in_anti5"] = [x in s_anti for x in zip(u["buy_date"], u["code6"])]

print("\n=== 4. OVERLAP WITH S4.3 10 ATTACK STRATEGIES (2026-08-17..12-07) ===")
for pflag, pname in [(True, "S4.3 is_pass=True"), (False, "S4.3 near-miss is_pass=False")]:
    sub = u[u["is_pass"] == pflag]
    print(f"--- {pname} (total={len(sub)}, avg ret_80={sub.ret_80.mean()*100:+.2f}%) ---")
    for col in ["in_core6", "in_ext", "in_anti5"]:
        hit = sub[sub[col]]
        noh = sub[~sub[col]]
        print(f"  {col:10s}: HIT n={len(hit):2d} avg={hit.ret_80.mean()*100 if len(hit) else 0:+6.2f}% WR={(hit.ret_80>0).mean()*100 if len(hit) else 0:5.1f}% | NO_HIT n={len(noh):3d} avg={noh.ret_80.mean()*100:+6.2f}%")
    if len(sub[sub["in_ext"] | sub["in_anti5"]]):
        print(sub[sub["in_ext"] | sub["in_anti5"]][["strategy","buy_date","code6","name","in_core6","in_ext","in_anti5","ret_80"]].to_string(index=False))

# 5. Simulate S4.3 single-slot empty-day fill test (2026-08-17..2026-12-07)!
# Load actual S4.3 merged trades from step5_forward_mirror_diffs or rebuild S4.3 08-17..12-07 trades
u_pass = u[u["is_pass"] == True].copy()
# S4.3 priority order
PRIO = {"s_duli_20cm": 1, "s_5ban": 2, "s_4to5": 3, "s_high": 4, "s_3to4": 5, "s_2to3": 6, "s_1to2": 7, "s_20cm_l2_inst": 8, "s_20cm_l4_v11": 9, "s_20cm_l1_lowopen": 10}
u_pass["prio"] = u_pass["strategy"].map(PRIO).fillna(99)
tdays = sorted(sfc[(sfc["date"] >= "2026-08-17") & (sfc["date"] <= "2026-12-03")]["date"].unique())

def sim_s43_plus_tgb(tgb_df, max_gap=3.0, excl_anti=True, fill_empty=False, only_clean=False):
    eq = 1.0
    free_idx = 0
    s43_cnt = tgb_cnt = blocked_s43 = 0
    s43_rets, tgb_rets = [], []
    t_idx = {d: i for i, d in enumerate(tdays)}
    for i, d in enumerate(tdays):
        if i < free_idx:
            # Check if an S4.3 signal was blocked while holding TGB!
            if len(u_pass[u_pass["buy_date"] == d]) > 0:
                blocked_s43 += 1
            continue
        cands = u_pass[u_pass["buy_date"] == d].sort_values(["prio", "base_score"], ascending=[True, False])
        if len(cands):
            r = cands.iloc[0]
            eq *= (1.0 + float(r["ret_80"]))
            s43_cnt += 1
            s43_rets.append(float(r["ret_80"]))
            ex_d = str(r["exit_date"])
            free_idx = t_idx.get(ex_d, i + 1)
            if free_idx <= i: free_idx = i + 1
        elif fill_empty:
            tc = tgb_df[(tgb_df["buy_d"] == d) & (tgb_df["gap_pct"] <= max_gap) & (tgb_df["sig_zdjk"].fillna(0) == 0) & (tgb_df["sig_reglet"].fillna(0) == 0)].copy()
            if excl_anti:
                tc = tc[~tc["c6"].isin(set(m[(m["buy_d"] == d) & (m["kol"].isin(ANTI5))]["c6"]))]
            if len(tc):
                # Equal-weight basket of that day's qualifying KOL picks (or top 1)
                ret_day = tc["r_d2_80"].dropna().mean()
                if np.isfinite(ret_day):
                    eq *= (1.0 + ret_day)
                    tgb_cnt += 1
                    tgb_rets.append(ret_day)
                    free_idx = i + 1  # Sold at T+1 close -> free on T+2? Wait: bought Mon open, sold Tue close -> blocks Tue morning!
                    free_idx = i + 2
    return eq, s43_cnt, tgb_cnt, blocked_s43, (np.mean(tgb_rets)*100 if tgb_rets else 0), (np.mean([x>0 for x in tgb_rets])*100 if tgb_rets else 0)

print("\n=== 5. S4.3 SINGLE-SLOT EMPTY-DAY FILL SIMULATION (2026-08-17..12-03, 80bps) ===")
for lbl, tdf, fe in [
    ("Baseline: Pure S4.3 (no TGB)", c6df, False),
    ("S4.3 + Empty-Day Fill: CLEAN4 (gap<=3%, no Anti5)", c4df, True),
    ("S4.3 + Empty-Day Fill: CORE6 (gap<=3%, no Anti5)", c6df, True),
    ("S4.3 + Empty-Day Fill: EXT_POS9 (gap<=3%, no Anti5)", m[m["kol"].isin(EXT_POS)], True),
]:
    eq, sc, tc, blk, tavg, twr = sim_s43_plus_tgb(tdf, max_gap=3.0, excl_anti=True, fill_empty=fe)
    print(f"  {lbl:52s} | EQ={eq:6.2f}x | S4.3={sc:2d} | TGB={tc:2d} (avg={tavg:+5.2f}%, WR={twr:4.1f}%) | S4.3_blocked={blk:2d}")

# Also simulate PURE STANDALONE TGB bucket (zero slot conflict with S4.3 — e.g. separate small sub-account / idle cash ONLY when NOT blocking S4.3, i.e., separate 20% sleeve!)
print("\n=== 6. SEPARATE SLEEVE (NO S4.3 SLOT CONFLICT): PURE TGB T+1 & ZT-RIDE (80bps) ===")
for lbl, tdf in [("CLEAN4 (玫瑰/翔宇/朱雀/阿意)", c4df), ("CORE6 (+胖刺猬/偶特)", c6df), ("EXT_POS9 (+小七哥/九凤/酒馆)", m[m["kol"].isin(EXT_POS)])]:
    sub = tdf[(tdf["gap_pct"] <= 3.0) & (tdf["sig_zdjk"].fillna(0) == 0)].copy()
    sub = sub[~sub.apply(lambda r: (r["buy_d"], r["c6"]) in s_anti, axis=1)]
    dew_d2 = sub.groupby("buy_d")["r_d2_80"].mean().dropna()
    dew_zt = sub.groupby("buy_d")["r_ztride80"].mean().dropna()
    # Non-overlapping T+1 compounding (step every 2 days)
    eq_d2 = 1.0
    last_i = -99
    t_idx = {d: i for i, d in enumerate(tdays)}
    n_nonov = 0
    for d in sorted(dew_d2.index):
        ii = t_idx.get(d, -1)
        if ii >= last_i + 2:
            eq_d2 *= (1.0 + dew_d2.loc[d])
            last_i = ii
            n_nonov += 1
    print(f"  {lbl:30s} | days={len(dew_d2):2d} | dEW_D2(80bps)={dew_d2.mean()*100:+5.2f}% (WR {(dew_d2>0).mean()*100:4.1f}%) | dEW_ZTR(80bps)={dew_zt.mean()*100:+5.2f}% | NonOverlap_Comp({n_nonov:2d}轮)={eq_d2:.2f}x")
