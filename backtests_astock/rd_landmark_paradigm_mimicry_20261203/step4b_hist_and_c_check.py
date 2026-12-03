#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4b_hist_and_c_check.py
1. Check why Strategy C Ph3 differed between Day4 (step3d) and Day5 (step4a), plus mark-to-market of 11-27/11-30 signals up to 12-02.
2. Check 2021-2026 historical SH vs SZ 5-board & regulatory risk-notice patterns across 6 years (to validate Eco-Switch out-of-sample!).
"""
import json, math, os, sqlite3, sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"

# 1. Inspect C Ph3 all 24 trades & compare Day3/Day4/Day5 and ret>=12% vs ret>=10% and MTM to 12-02
c = pd.read_csv(f"{OUT}/strategy_c_trades_2026.csv")
df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
g_map = {tk: g.sort_values("date_str").reset_index(drop=True) for tk, g in df.groupby("ticker")}

c_ph3 = c[c["entry_date"] >= "2026-11-01"].copy()
d3_rets, d4_rets, d5_rets, mtm_rets = [], [], [], []
for _, r in c_ph3.iterrows():
    gt = g_map[r["ticker"]]
    ei = gt.index[gt["date_str"] == r["entry_date"]].tolist()[0]
    eop = float(gt.loc[ei, "adj_open"])
    d3 = round((float(gt.loc[ei+2, "adj_close"])/eop - 1 - 0.003)*100, 2) if ei+2 < len(gt) else np.nan
    d4 = round((float(gt.loc[ei+3, "adj_close"])/eop - 1 - 0.003)*100, 2) if ei+3 < len(gt) else np.nan
    d5 = round((float(gt.loc[ei+4, "adj_close"])/eop - 1 - 0.003)*100, 2) if ei+4 < len(gt) else np.nan
    mtm = round((float(gt.iloc[-1]["adj_close"])/eop - 1 - 0.003)*100, 2)
    d3_rets.append(d3); d4_rets.append(d4); d5_rets.append(d5); mtm_rets.append(mtm)
c_ph3["d3"] = d3_rets; c_ph3["d4"] = d4_rets; c_ph3["d5"] = d5_rets; c_ph3["mtm_1202"] = mtm_rets
print("=== 1. STRATEGY C Ph3 ALL ROWS (Day3 / Day4 / Day5 / MTM_1202) ===")
print(c_ph3[["code","name","entry_date","ret_1d_sig","float_mv_yi","amt_yi","d3","d4","d5","mtm_1202"]].to_string(index=False))

for tag, sub in [
    ("All C_Ph3 completed d4", c_ph3[c_ph3["d4"].notna()]),
    ("All C_Ph3 completed d5", c_ph3[c_ph3["d5"].notna()]),
    ("C_Ph3 (ret_1d>=12%) completed d4", c_ph3[(c_ph3["ret_1d_sig"] >= 12.0) & c_ph3["d4"].notna()]),
    ("C_Ph3 (ret_1d>=12%) completed d5", c_ph3[(c_ph3["ret_1d_sig"] >= 12.0) & c_ph3["d5"].notna()]),
    ("C_Ph3 (11-27..12-01 MTM to 12-02)", c_ph3[c_ph3["entry_date"] >= "2026-11-27"]),
    ("C_Ph3 (amt>=20yi, mv>=80yi) MTM/d5", c_ph3[(c_ph3["amt_yi"] >= 20.0) & (c_ph3["float_mv_yi"] >= 80.0)]),
]:
    col = "d4" if "d4" in tag else ("d5" if "d5" in tag else "mtm_1202")
    vals = sub[col].dropna()
    if len(vals):
        print(f"  {tag:36s}: n={len(vals):2d}, win={(vals>0).mean()*100:5.1f}%, mean={vals.mean():+6.2f}%, med={vals.median():+6.2f}%")

# 2. Check 2021-2026 historical SH vs SZ 5-board episodes + cninfo risk notices (fast scan on a_daily >= 2021-01-01)
print("\n=== 2. 2021-2026 HISTORICAL SH vs SZ 5-BOARD & REGULATORY RISK CHECK ===")
cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]
da = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_daily.parquet", columns=cols)
da = da[da["date"] >= "2021-01-01"].copy()
da["code"] = da["ticker"].str.slice(0, 6)
da = da[da["code"].str.startswith(("00", "60"))].copy()
st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
# Also load PIT isST from valuation
val = pd.read_parquet(f"{BASE}/data/a_valuation_isst_pit_2015_2026.parquet", columns=["date", "ticker", "isST"])
val = val[val["date"] >= "2021-01-01"]
st_pairs = set(zip(val.loc[val["isST"]==1, "date"], val.loc[val["isST"]==1, "ticker"].str.slice(0,6)))

da["date_str"] = da["date"].dt.strftime("%Y-%m-%d")
da = da.sort_values(["ticker", "date_str"]).reset_index(drop=True)
qf = da["qfq_factor"].replace(0, np.nan).fillna(1.0)
da["adj_open"] = da["open"] / qf
g = da.groupby("ticker", sort=False)
da["prev_adj_c"] = g["adj_close"].shift(1)
da["prev_c_eff"] = da["prev_adj_c"] * qf
da["ret_1d"] = da["adj_close"] / da["prev_adj_c"] - 1.0
da["zt_eff"] = np.floor(da["prev_c_eff"] * 1.10 * 100.0 + 0.5) / 100.0
da["dt_eff"] = np.floor(da["prev_c_eff"] * 0.90 * 100.0 + 0.5) / 100.0
da["is_zt"] = (da["close"] > 0) & (da["prev_c_eff"] > 0) & (da["close"] >= da["zt_eff"] - 0.005) & (da["ret_1d"] >= 0.092)
da["is_dt"] = (da["close"] > 0) & (da["prev_c_eff"] > 0) & (da["close"] <= da["dt_eff"] + 0.005)
da["is_yizi"] = da["is_zt"] & (da["open"] >= da["zt_eff"] - 0.005) & (da["low"] >= da["zt_eff"] - 0.005)

# Streak
streaks = np.zeros(len(da), dtype=np.int32)
tks = da["ticker"].values; dts = da["date_str"].values; cds = da["code"].values; zts = da["is_zt"].values
cur_tk = None; st = 0
for i in range(len(da)):
    if tks[i] != cur_tk:
        cur_tk = tks[i]; st = 0
    if (dts[i], cds[i]) in st_pairs or cds[i] in st_u:
        st = 0
    elif zts[i]:
        st += 1
    else:
        st = 0
    streaks[i] = st
da["streak"] = streaks

conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
ep_hist = []
for tk, gt in da[da["ticker"].isin(da.loc[da["streak"]>=5, "ticker"].unique())].groupby("ticker", sort=False):
    gt = gt.sort_values("date_str").reset_index(drop=True)
    c6 = tk[:6]; mkt = "SH" if c6.startswith("6") else "SZ"
    n = len(gt); i = 0
    while i < n:
        if gt.loc[i, "streak"] == 5:
            j = i + 1; ei = None
            while j < n:
                prev_c_eff = float(gt.loc[j-1, "adj_close"]) * float(gt.loc[j, "qfq_factor"] or 1.0)
                op = float(gt.loc[j, "open"])
                gap = op / prev_c_eff - 1.0 if prev_c_eff > 0 else 9.9
                if (not bool(gt.loc[j, "is_yizi"])) and gap <= 0.055 + 1e-8 and op > 0:
                    ei = j; break
                if bool(gt.loc[j, "is_zt"]):
                    j += 1
                else:
                    break
            end_w = ei if ei is not None else j
            while end_w < n and gt.loc[end_w, "streak"] >= 5:
                end_w += 1
            if ei is not None and ei + 3 < n:
                ed = gt.loc[ei, "date_str"]
                e_aop = float(gt.loc[ei, "adj_open"])
                # Day4 close with simple dt_defer
                r4 = gt.loc[ei+3]
                exit_aop = float(r4["adj_close"])
                if bool(r4["is_dt"]):
                    for k in range(ei+4, n):
                        rk = gt.loc[k]
                        if not (bool(rk["is_dt"]) and float(rk["open"]) <= float(rk["dt_eff"])+0.005 and float(rk["high"]) <= float(rk["dt_eff"])+0.005) and float(rk["open"])>0:
                            exit_aop = float(rk["adj_open"]); break
                ret4 = (exit_aop / e_aop - 1.0 - 0.003) * 100.0
                dt10 = (pd.Timestamp(ed) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
                crows = conn_c.execute("SELECT title FROM notices WHERE sec_code=? AND pub_datetime_cst>=? AND pub_datetime_cst<=?", (c6, dt10, f"{ed} 09:25:00")).fetchall()
                risk_cnt = sum(1 for (t,) in crows if "风险提示" in t and ("交易" in t or "波动" in t))
                halt_cnt = sum(1 for (t,) in crows if "停牌核查" in t)
                ep_hist.append({"yr": ed[:4], "ed": ed, "code": c6, "mkt": mkt, "ret4": ret4, "risk10": risk_cnt, "halt10": halt_cnt})
            i = max(i+1, end_w)
        else:
            i += 1
conn_c.close()

eh = pd.DataFrame(ep_hist)
eh.to_csv(f"{OUT}/hist_5b_2021_2026_sh_sz.csv", index=False)
print("Total 2021-2026 bought 5B trades:", len(eh))
print(eh.groupby(["yr", "mkt"]).agg(
    n=("ret4", "count"),
    win=("ret4", lambda s: round((s>0).mean()*100, 1)),
    avg=("ret4", lambda s: round(s.mean(), 2)),
    avg_risk10=("risk10", lambda s: round(s.mean(), 2)),
    pct_risk2=("risk10", lambda s: round((s>=2).mean()*100, 1)),
).to_string())
print("\n=== Risk10d == 0 vs Risk10d >= 2 across ALL 2021-2026 ===")
print("  risk10 == 0:", len(eh[eh["risk10"]==0]), "win=", round((eh.loc[eh["risk10"]==0,"ret4"]>0).mean()*100,1), "avg=", round(eh.loc[eh["risk10"]==0,"ret4"].mean(),2))
print("  risk10 == 1:", len(eh[eh["risk10"]==1]), "win=", round((eh.loc[eh["risk10"]==1,"ret4"]>0).mean()*100,1), "avg=", round(eh.loc[eh["risk10"]==1,"ret4"].mean(),2))
print("  risk10 >= 2:", len(eh[eh["risk10"]>=2]), "win=", round((eh.loc[eh["risk10"]>=2,"ret4"]>0).mean()*100,1), "avg=", round(eh.loc[eh["risk10"]>=2,"ret4"].mean(),2))
