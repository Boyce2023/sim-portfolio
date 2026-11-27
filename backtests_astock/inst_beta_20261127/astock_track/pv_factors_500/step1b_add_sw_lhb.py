#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_add_sw_lhb.py
Builds strict PIT Shenwan 2021 L1/L2/L3 (T, N) IDs from sw_stock.xls + sw_code.xls (5,930 stocks)
and PIT LHB institutional seat net-buy (T, N) from lhb_buy/sell.parquet (2021-01-04..2026-11-26).
"""
from __future__ import annotations
import os, json, time
import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA = f"{ROOT}/sim-portfolio/data"
CACHE = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500/_cache"


def main():
    t0 = time.time()
    p = np.load(f"{CACHE}/panel_2d.npz")
    dates = pd.DatetimeIndex(p["dates"])
    tickers = p["tickers"]
    T, N = len(dates), len(tickers)

    c6_to_cols = {}
    for j, t in enumerate(tickers):
        c6_to_cols.setdefault(str(t)[:6], []).append(j)

    # 1. Shenwan PIT L1/L2/L3 from sw_stock.xls + sw_code.xls
    swc = pd.read_excel(f"{ROOT}/sim-portfolio/backtest/2026-10-08-sector/sw_code.xls")
    swc["行业代码"] = swc["行业代码"].astype(str).str.strip()
    l1_map = dict(zip(swc["行业代码"], swc["一级行业名称"].fillna("未知").astype(str)))
    l2_map = dict(zip(swc["行业代码"], swc["二级行业名称"].fillna(swc["一级行业名称"]).fillna("未知").astype(str)))
    l3_map = dict(zip(swc["行业代码"], swc["三级行业名称"].fillna(swc["二级行业名称"]).fillna("未知").astype(str)))

    sws = pd.read_excel(f"{ROOT}/sim-portfolio/backtest/2026-10-08-sector/sw_stock.xls")
    sws["c6"] = sws["股票代码"].astype(str).str.zfill(6)
    sws["ind_code"] = sws["行业代码"].astype(str).str.strip()
    sws["in_dt"] = pd.to_datetime(sws["计入日期"]).dt.normalize()
    sws = sws.sort_values(["c6", "in_dt"])

    # Assign latest known industry per stock (and PIT assignment along T if stock switched)
    # Build discrete category lists
    all_l1 = sorted(set(l1_map.values()) | {"未知"})
    all_l2 = sorted(set(l2_map.values()) | {"未知"})
    all_l3 = sorted(set(l3_map.values()) | {"未知"})
    l1_to_i = {k: i for i, k in enumerate(all_l1)}
    l2_to_i = {k: i for i, k in enumerate(all_l2)}
    l3_to_i = {k: i for i, k in enumerate(all_l3)}

    sw_l1 = np.full((T, N), l1_to_i["未知"], dtype=np.int16)
    sw_l2 = np.full((T, N), l2_to_i["未知"], dtype=np.int16)
    sw_l3 = np.full((T, N), l3_to_i["未知"], dtype=np.int16)

    covered = 0
    for c6, grp in sws.groupby("c6"):
        cols = c6_to_cols.get(c6)
        if not cols:
            continue
        covered += len(cols)
        rows = list(grp.itertuples(index=False))
        # Pre-first-in_dt fallback to earliest known entry (e.g. SW2021 mapping retroactively labeled at listing)
        first_ic = rows[0].ind_code
        for j in cols:
            sw_l1[:, j] = l1_to_i.get(l1_map.get(first_ic, "未知"), l1_to_i["未知"])
            sw_l2[:, j] = l2_to_i.get(l2_map.get(first_ic, "未知"), l2_to_i["未知"])
            sw_l3[:, j] = l3_to_i.get(l3_map.get(first_ic, "未知"), l3_to_i["未知"])
        for r in rows:
            i0 = dates.searchsorted(r.in_dt, side="left")
            if i0 < T:
                ic = r.ind_code
                i1 = l1_to_i.get(l1_map.get(ic, "未知"), l1_to_i["未知"])
                i2 = l2_to_i.get(l2_map.get(ic, "未知"), l2_to_i["未知"])
                i3 = l3_to_i.get(l3_map.get(ic, "未知"), l3_to_i["未知"])
                for j in cols:
                    sw_l1[i0:, j] = i1
                    sw_l2[i0:, j] = i2
                    sw_l3[i0:, j] = i3

    # 2. LHB institutional seats ("机构专用") net buy (2021-01-04 .. 2026-11-26)
    lb = pd.read_parquet(f"{ROOT}/sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet",
                         columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "TRADE_ID"])
    ls = pd.read_parquet(f"{ROOT}/sim-portfolio/backtest/2026-10-20-lhasa/lhb_sell.parquet",
                         columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "TRADE_ID"])
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb_inst = lhb[lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用")].drop_duplicates(
        subset=["TRADE_DATE", "SECURITY_CODE", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"]
    ).copy()
    # Deduplicate same dept/trade_id if appearing in both buy and sell top-5
    lhb_inst["dt"] = pd.to_datetime(lhb_inst["TRADE_DATE"]).dt.normalize()
    lhb_inst["c6"] = lhb_inst["SECURITY_CODE"].astype(str).str.zfill(6)
    agg = lhb_inst.groupby(["dt", "c6"], as_index=False)["NET"].sum()

    lhb_inst_net = np.zeros((T, N), dtype=np.float32)
    dt_map = {d: i for i, d in enumerate(dates)}
    for dt_v, c6, net_v in zip(agg["dt"].values, agg["c6"].values, agg["NET"].values):
        i = dt_map.get(pd.Timestamp(dt_v), -1)
        if i >= 0 and c6 in c6_to_cols:
            for j in c6_to_cols[c6]:
                lhb_inst_net[i, j] = float(net_v)

    np.savez(
        f"{CACHE}/sw_lhb.npz",
        sw_l1=sw_l1, sw_l2=sw_l2, sw_l3=sw_l3,
        lhb_inst_net=lhb_inst_net,
    )
    with open(f"{CACHE}/sw_names.json", "w") as f:
        json.dump({"l1": all_l1, "l2": all_l2, "l3": all_l3}, f, ensure_ascii=False)
    print(f"[step1b DONE] sw covered={covered}/{N}, lhb nonzero={(lhb_inst_net != 0).sum()}, time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
