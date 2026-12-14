#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_benchmark_anatomy.py — 2026 anatomy of 000530 (冰山冷热) and 600410 (华胜天成)."""
import os, sys, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import numpy as np
import pandas as pd

OUT_DIR = "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w1_anatomy"
SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
LHB_B = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_S = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_sell.parquet"
ZSXQ_PQ = "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet"
TGB_PQ = "sim-portfolio/data/tgb_kol_atomic_fragments.parquet"

CAT_NAMES = {"自然人","中小投资者","其他自然人","机构投资者","深股通投资者","沪股通投资者","机构","沪股通","深股通","投资者分类"}

def load_data():
    cols = ["date","code6","name","open","high","low","close","pre_close","ret","open_ret","intraday_ret",
            "amt_yi","turn_pct","real_free_mcap_yi","ret_5d","ret_10d","ret_20d","dd_from_20d_high",
            "dist_ma5","dist_ma20","is_zt","is_yizi","is_dt","streak","zt_cnt_20d","zt_cnt_60d",
            "seal_ratio","reopen_cnt","lhb_listed","lhb_inst_net_yi","lhb_youzi_net_yi",
            "lhb_quant_net_yi","lhb_lasa_buy_pct","zdjk_active","reg_letter_10d","tox_90d"]
    sfc = pd.read_parquet(SFC_PQ, columns=cols, filters=[("code6","in",["000530","600410"]),("date",">=","2026-01-01")])
    sfc = sfc.sort_values(["code6","date"]).reset_index(drop=True)
    lb = pd.read_parquet(LHB_B)
    ls = pd.read_parquet(LHB_S)
    for d in (lb, ls):
        d["date"] = d["TRADE_DATE"].astype(str).str[:10]
        d["code6"] = d["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lb = lb[(lb["code6"].isin(["000530","600410"])) & (lb["date"]>="2026-01-01")].copy()
    ls = ls[(ls["code6"].isin(["000530","600410"])) & (ls["date"]>="2026-01-01")].copy()
    zsxq = pd.read_parquet(ZSXQ_PQ, filters=[("code6","in",["000530","600410"]),("trade_date",">=","2026-01-01")])
    tgb = pd.read_parquet(TGB_PQ)
    return sfc, lb, ls, zsxq, tgb

def dedup_lhb(lb, ls):
    raw = pd.concat([lb.assign(side="B"), ls.assign(side="S")], ignore_index=True)
    raw = raw[~raw["OPERATEDEPT_NAME"].isin(CAT_NAMES) & (~raw["EXPLANATION"].astype(str).str.contains("严重异常期间", na=False))].copy()
    for c in ("BUY","SELL","NET"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0.0) / 1e4  # 万元
    raw["is_3d"] = raw["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    raw = raw.drop_duplicates(subset=["date","code6","TRADE_ID","OPERATEDEPT_CODE","BUY","SELL"]).copy()
    return raw

def analyze_stock(code, sfc, lhb_raw, zsxq, tgb):
    df = sfc[sfc["code6"]==code].copy().reset_index(drop=True)
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["dist_ma10"] = df["close"] / df["ma10"] - 1.0
    df["ret_30d"] = df["close"] / df["close"].shift(30) - 1.0
    nm = df["name"].iloc[-1]
    sub_z = zsxq[zsxq["code6"]==code].set_index("trade_date")
    df["zsxq_eod_cnt"] = df["date"].map(sub_z["eod_indep_cnt"]).fillna(0)
    df["zsxq_eod_z60"] = df["date"].map(sub_z["eod_all_z60"]).fillna(0)

    # TGB mentions
    tgb_hits = tgb[tgb["raw_text"].str.contains(nm, na=False)][["pub_dt","target_trade_date","tradable_at_open","kol"]]

    # Focus active windows (where zt_cnt_20d >= 1 or |ret| >= 0.07 or lhb_listed)
    act = df[(df["zt_cnt_20d"]>=1) | (df["lhb_listed"]) | (df["ret"].abs()>=0.08)]
    lhb_c = lhb_raw[lhb_raw["code6"]==code].sort_values(["date","is_3d","TRADE_ID","BUY"], ascending=[True,True,True,False])

    # Seat repeat summary (1d preferred or all)
    seat_cnt = lhb_c.groupby(["OPERATEDEPT_CODE","OPERATEDEPT_NAME"]).agg(
        days=("date","nunique"),
        buy_days=("BUY", lambda x: int((x>0).sum())),
        sell_days=("SELL", lambda x: int((x>0).sum())),
        tot_buy_w=("BUY","sum"),
        tot_sell_w=("SELL","sum"),
        tot_net_w=("NET","sum"),
        dates=("date", lambda x: ",".join(sorted(set(x))))
    ).reset_index().sort_values(["days","tot_buy_w"], ascending=[False,False])

    return {
        "code": code, "name": nm,
        "active_rows": act[["date","open_ret","ret","intraday_ret","amt_yi","turn_pct","is_zt","is_yizi","is_dt","streak","zt_cnt_20d","dist_ma5","dist_ma10","dist_ma20","ret_10d","ret_30d","lhb_youzi_net_yi","lhb_quant_net_yi","lhb_lasa_buy_pct","zdjk_active","zsxq_eod_cnt","zsxq_eod_z60"]],
        "lhb_timeline": lhb_c[["date","is_3d","EXPLANATION","OPERATEDEPT_CODE","OPERATEDEPT_NAME","BUY","SELL","NET"]],
        "repeat_seats": seat_cnt,
        "tgb_hits": tgb_hits,
    }

def main():
    sfc, lb, ls, zsxq, tgb = load_data()
    lhb_raw = dedup_lhb(lb, ls)
    summary = {}
    for code in ["000530", "600410"]:
        res = analyze_stock(code, sfc, lhb_raw, zsxq, tgb)
        res["active_rows"].to_csv(f"{OUT_DIR}/{code}_2026_active_timeline.csv", index=False)
        res["lhb_timeline"].to_csv(f"{OUT_DIR}/{code}_2026_lhb_timeline.csv", index=False)
        res["repeat_seats"].to_csv(f"{OUT_DIR}/{code}_2026_repeat_seats.csv", index=False)
        res["tgb_hits"].to_csv(f"{OUT_DIR}/{code}_2026_tgb_hits.csv", index=False)
        print(f"=== {code} {res['name']} ===")
        print("Active days:", len(res["active_rows"]), "LHB rows:", len(res["lhb_timeline"]), "TGB hits:", len(res["tgb_hits"]))
        print("Top 15 repeat seats:")
        print(res["repeat_seats"].head(15)[["OPERATEDEPT_CODE","OPERATEDEPT_NAME","days","tot_buy_w","tot_sell_w","tot_net_w","dates"]].to_string(index=False))
        print("\nTGB hits:")
        print(res["tgb_hits"].to_string(index=False))

if __name__ == "__main__":
    main()
