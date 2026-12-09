#!/usr/bin/env python3
"""Archive Danghongburang dataset permanently & evaluate picks under S4.3 / astock2 frameworks."""
import os, shutil
import numpy as np
import pandas as pd

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
RD = os.path.join(BASE, "backtests_astock/rd_danghongburang_20261209")
DATA = os.path.join(BASE, "data")

# 1. Permanent archive into sim-portfolio/data/
df_comp = pd.read_parquet(os.path.join(RD, "enriched_complete_picks.parquet"))
df_top5 = pd.read_parquet(os.path.join(RD, "enriched_top5only_picks.parquet"))
df_all = pd.concat([df_comp, df_top5], ignore_index=True)
df_all.to_parquet(os.path.join(DATA, "danghongburang_weekly_picks_2023_2026.parquet"), index=False)
df_all.to_csv(os.path.join(DATA, "danghongburang_weekly_picks_2023_2026.csv"), index=False)
print(f"[ARCHIVE] Saved {len(df_all)} rows ({len(df_comp)} complete + {len(df_top5)} top5only) -> data/danghongburang_weekly_picks_2023_2026.{{parquet,csv}}")

# 2. Load full daily PIT bars (2023-2026) to compute exact multi-horizon paths, ZT-ride exits, and same-day A-share peer baselines!
sfc = pd.read_parquet(
    os.path.join(BASE, "data/feature_store/stock_flow_chip_pit.parquet"),
    columns=["date", "code6", "board_type", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "ret_5d", "ret_20d", "amt_yi", "real_free_mcap_yi"],
)
sfc["date"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
sfc = sfc[sfc["date"] >= "2022-12-01"].sort_values(["code6", "date"]).reset_index(drop=True)

# Forward shifts by stock (t=0 is buy day = week_start Monday; sig_date = t-1 Friday!)
g = sfc.groupby("code6")
for k in (1, 2, 3, 4, 5, 10, 20):
    sfc[f"c_p{k}"] = g["close"].shift(-k)
    sfc[f"o_p{k}"] = g["open"].shift(-k)
    sfc[f"zt_p{k}"] = g["is_zt"].shift(-k)
    sfc[f"dt_p{k}"] = g["is_dt"].shift(-k)
sfc["sig_date"] = g["date"].shift(1)
sfc["sig_ret"] = g["ret"].shift(1)
sfc["sig_is_zt"] = g["is_zt"].shift(1)
sfc["sig_streak"] = g["streak"].shift(1)
sfc["sig_ret5"] = g["ret_5d"].shift(1)
sfc["sig_ret20"] = g["ret_20d"].shift(1)
sfc["sig_amt"] = g["amt_yi"].shift(1)

# Classify EVERY stock-day into our strategy jurisdiction based STRICTLY on T-1 (Friday) close!
def classify_df(d):
    is20 = d["code6"].str.startswith(("30", "68"))
    is10 = d["code6"].str.startswith(("00", "60"))
    conds = [
        is10 & (d["sig_streak"] == 1),
        is10 & (d["sig_streak"] >= 2),
        is20 & ((d["sig_is_zt"] == True) | (d["sig_ret"] >= 0.10)),
        (~d["sig_is_zt"].fillna(False)) & (d["sig_ret20"] >= 0.15),
        (~d["sig_is_zt"].fillna(False)) & (d["sig_ret"] > 0.01) & (d["sig_ret20"] < 0.15),
        (~d["sig_is_zt"].fillna(False)) & (d["sig_ret"] <= 0.01),
    ]
    labels = [
        "1_10cm首板(一进二管辖)",
        "2_10cm连板(二进三以上管辖)",
        "3_20cm涨停/大阳(20cm管辖)",
        "4_非涨停趋势强势(中线管辖)",
        "5_低位温和收阳(启动波段)",
        "6_周五收绿/横盘(回调低吸)",
    ]
    return np.select(conds, labels, default="7_北交/其他")

sfc["bucket"] = classify_df(sfc)

# Compute realistic returns for EVERY stock-day (buy Monday open, NOT yizi, minus 80bps!)
def zt_ride_ret(row):
    # Our S4.3 short-term exit: buy Mon open; if Mon not ZT -> sell Tue close (T+1); if Mon ZT -> ride until first non-ZT day close (up to D4), defer if DT!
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
    ex = row["c_p4"]
    return (ex / op - 1.0) - 0.008 if pd.notna(ex) else np.nan

# Merge complete tradable picks with sfc on (week_start, code6)
picks = df_comp[(~df_comp["is_cash"]) & (df_comp["code6"].notna())].copy()
picks["code6"] = picks["code6"].astype(str).str.zfill(6)
m = picks.merge(sfc, left_on=["week_start", "code6"], right_on=["date", "code6"], how="inner", suffixes=("", "_sfc"))
m = m[~m["is_yizi"].fillna(False)].copy()
m["yr"] = m["week_start"].str[:4]

# Multi-horizon returns from Monday open (minus 80bps) & from Monday close (avoiding Monday open gap, minus 80bps!)
m["r_mon_oc"] = (m["close"] / m["open"] - 1.0) - 0.008
m["r_t1_cl"] = (m["c_p1"] / m["open"] - 1.0) - 0.008
m["r_t2_cl"] = (m["c_p2"] / m["open"] - 1.0) - 0.008
m["r_t4_cl"] = (m["c_p4"] / m["open"] - 1.0) - 0.008
m["r_t10_cl"] = (m["c_p10"] / m["open"] - 1.0) - 0.008
m["r_t20_cl"] = (m["c_p20"] / m["open"] - 1.0) - 0.008
m["r_ztride"] = m.apply(zt_ride_ret, axis=1)
# Avoid Monday open gap: buy Monday close -> sell T+1 / T+4 / T+10 / T+20!
m["r_mc_t1"] = (m["c_p1"] / m["close"] - 1.0) - 0.008
m["r_mc_t4"] = (m["c_p4"] / m["close"] - 1.0) - 0.008
m["r_mc_t10"] = (m["c_p10"] / m["close"] - 1.0) - 0.008
m["r_mc_t20"] = (m["c_p20"] / m["close"] - 1.0) - 0.008
m["mon_zt"] = m["is_zt"].fillna(False).astype(int)

# Compute same-day A-share peer baseline for each (week_start, bucket) & all-A!
wk_dates = set(m["week_start"].unique())
mkt = sfc[sfc["date"].isin(wk_dates) & (~sfc["is_yizi"].fillna(False)) & (~sfc["is_st"].fillna(False))].copy()
mkt["m_t1"] = (mkt["c_p1"] / mkt["open"] - 1.0) - 0.008
mkt["m_t4"] = (mkt["c_p4"] / mkt["open"] - 1.0) - 0.008
mkt["m_t10"] = (mkt["c_p10"] / mkt["open"] - 1.0) - 0.008
mkt["m_t20"] = (mkt["c_p20"] / mkt["open"] - 1.0) - 0.008
mkt["m_mc4"] = (mkt["c_p4"] / mkt["close"] - 1.0) - 0.008
mkt["m_zt"] = mkt["is_zt"].fillna(False).astype(int)

all_a_day = mkt.groupby("date")[["m_t1", "m_t4", "m_t10", "m_t20", "m_mc4"]].mean().add_prefix("allA_")
bkt_day = mkt.groupby(["date", "bucket"])[["m_t1", "m_t4", "m_t10", "m_t20", "m_zt"]].mean().add_prefix("peer_")
m = m.merge(all_a_day, left_on="week_start", right_index=True, how="left")
m = m.merge(bkt_day, left_on=["week_start", "bucket"], right_index=True, how="left")

print(f"\n=== 1. DAY-BY-DAY PATH (n={len(m)}, ALL vs 2025-2026, net 80bps) ===")
for tag, sub in [("ALL 2023-2026", m), ("2025-2026 ONLY", m[m["yr"].isin(["2025", "2026"])]), ("2026 ONLY", m[m["yr"] == "2026"])]:
    print(f"  [{tag:14s} n={len(sub):3d}] MonO->C={sub.r_mon_oc.mean()*100:+.2f}% | T+1={sub.r_t1_cl.mean()*100:+.2f}% (vsA {(sub.r_t1_cl-sub.allA_m_t1).mean()*100:+.2f}pp) | ZTRide={sub.r_ztride.mean()*100:+.2f}% (WR {(sub.r_ztride>0).mean()*100:.1f}%) | D5={sub.r_t4_cl.mean()*100:+.2f}% (vsA {(sub.r_t4_cl-sub.allA_m_t4).mean()*100:+.2f}pp) | D10={sub.r_t10_cl.mean()*100:+.2f}% (vsA {(sub.r_t10_cl-sub.allA_m_t10).mean()*100:+.2f}pp) | D20={sub.r_t20_cl.mean()*100:+.2f}% (vsA {(sub.r_t20_cl-sub.allA_m_t20).mean()*100:+.2f}pp)")
    print(f"     Avoid Mon Gap (Buy Mon Close): ->T+1={sub.r_mc_t1.mean()*100:+.2f}% | ->D5={sub.r_mc_t4.mean()*100:+.2f}% (vsA {(sub.r_mc_t4-sub.allA_m_mc4).mean()*100:+.2f}pp) | ->D10={sub.r_mc_t10.mean()*100:+.2f}% | ->D20={sub.r_mc_t20.mean()*100:+.2f}%")

print("\n=== 2. STRATEGY JURISDICTION BREAKDOWN (ALL 2023-2026 & 2025-2026, vs SAME-DAY PEER BASELINE!) ===")
for bkt, sub in m.groupby("bucket"):
    s2526 = sub[sub["yr"].isin(["2025", "2026"])]
    print(f"  {bkt:26s} | n={len(sub):3d} (25-26:{len(s2526):3d}) | MonZT={sub.mon_zt.mean()*100:4.1f}% (peer {sub.peer_m_zt.mean()*100:4.1f}%) | ZTRide={sub.r_ztride.mean()*100:+6.2f}% (25-26:{s2526.r_ztride.mean()*100:+6.2f}%) | T+1={sub.r_t1_cl.mean()*100:+5.2f}% (vsPeer {(sub.r_t1_cl-sub.peer_m_t1).mean()*100:+5.2f}pp) | D5={sub.r_t4_cl.mean()*100:+5.2f}% (vsPeer {(sub.r_t4_cl-sub.peer_m_t4).mean()*100:+5.2f}pp) | D20={sub.r_t20_cl.mean()*100:+5.2f}% (vsPeer {(sub.r_t20_cl-sub.peer_m_t20).mean()*100:+5.2f}pp)")

print("\n=== 3. ACTIVE 12 CONTESTANTS: STYLE MIX + ZT-RIDE + T+1 + D20 ALPHA (2025-2026) ===")
act_players = set(m[m["week_end"] >= "2026-10-01"]["player"].unique())
rows_p = []
for pl in sorted(act_players):
    s = m[(m["player"] == pl) & (m["yr"].isin(["2025", "2026"]))]
    if len(s) < 5: continue
    top_bkt = s["bucket"].value_counts().index[0].split("_")[1]
    pct_zt = (s["sig_is_zt"] == True).mean() * 100
    rows_p.append({
        "player": pl, "n2526": len(s), "style": top_bkt[:10], "friZT%": round(pct_zt, 0),
        "ztride%": round(s["r_ztride"].mean()*100, 2), "ztr_WR%": round((s["r_ztride"]>0).mean()*100, 1),
        "t1%": round(s["r_t1_cl"].mean()*100, 2), "t1_vsPeer": round((s["r_t1_cl"]-s["peer_m_t1"]).mean()*100, 2),
        "d5%": round(s["r_t4_cl"].mean()*100, 2), "d20%": round(s["r_t20_cl"].mean()*100, 2),
        "d20_vsA": round((s["r_t20_cl"]-s["allA_m_t20"]).mean()*100, 2),
    })
print(pd.DataFrame(rows_p).sort_values("ztride%", ascending=False).to_string(index=False))

# Save detailed framework-routed CSV too
m.to_csv(os.path.join(RD, "step5_framework_routed_picks.csv"), index=False)
