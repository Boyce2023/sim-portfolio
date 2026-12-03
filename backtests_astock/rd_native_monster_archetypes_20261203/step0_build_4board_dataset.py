#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_build_4board_dataset.py
Build complete 4-board (SZ10, SH10, 20cm, 30cm_BJ) PIT enriched daily dataset up to 2026-12-02.
Reads production DBs strictly mode=ro, zero yfinance, writes only inside rd_native_monster_archetypes_20261203.
"""
import concurrent.futures
import glob
import json
import os
import sqlite3
import sys
import time
import urllib.request
import numpy as np
import pandas as pd

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
assert "yfinance" not in sys.modules, "D12 violation"

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def fetch_sina_bse_list():
    bjs = []
    for p in range(1, 10):
        url = (
            f"https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"Market_Center.getHQNodeData?page={p}&num=100&sort=symbol&asc=1&node=hs_bjs&symbol=&_s_r_a=init"
        )
        req = urllib.request.Request(url, headers={**UA, "Referer": "https://finance.sina.com.cn"})
        res = urllib.request.urlopen(req, timeout=10).read().decode("gbk", "ignore")
        arr = json.loads(res) if res.strip().startswith("[") else []
        if not arr:
            break
        bjs.extend(arr)
    return {str(x["code"]).zfill(6): x.get("name", "") for x in bjs}


def fetch_one_bse_kline(c6):
    url0 = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=0.{c6}"
        f"&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
        f"&klt=101&fqt=0&beg=20250101&end=20261202"
    )
    url1 = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=0.{c6}"
        f"&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53"
        f"&klt=101&fqt=1&beg=20250101&end=20261202"
    )
    for attempt in range(3):
        try:
            d0 = json.loads(urllib.request.urlopen(urllib.request.Request(url0, headers=UA), timeout=10).read().decode())
            d1 = json.loads(urllib.request.urlopen(urllib.request.Request(url1, headers=UA), timeout=10).read().decode())
            k0 = (d0.get("data") or {}).get("klines") or []
            k1 = (d1.get("data") or {}).get("klines") or []
            qfq_map = {}
            for ln in k1:
                ps = ln.split(",")
                qfq_map[ps[0]] = float(ps[2])
            rows = []
            for ln in k0:
                ps = ln.split(",")
                dt = ps[0]
                op, cl, hi, lo = float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])
                vol_hand = float(ps[5])
                amt = float(ps[6])
                turn_pct = float(ps[10])
                turn = turn_pct / 100.0
                adj_c = qfq_map.get(dt, cl)
                qf = (cl / adj_c) if (adj_c and adj_c > 0 and cl > 0) else 1.0
                # oshare: volume in shares / turn (note Eastmoney BSE vol is in hands=100 shares? Wait check!)
                oshare = (amt / (turn * cl)) if (turn > 0 and cl > 0) else np.nan
                rows.append({
                    "date": dt,
                    "ticker": f"{c6}.BJ",
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "adj_close": adj_c,
                    "volume": vol_hand * 100.0,
                    "amount": amt,
                    "oshare": oshare,
                    "turn": turn,
                    "qfq_factor": qf,
                })
            return rows
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


def build_bse_parquet():
    cache_p = f"{OUT}/bj_daily_2025_202612.parquet"
    bj_old = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/bj_daily.parquet")
    bj_first_date = bj_old.groupby("ticker")["date"].min().dt.strftime("%Y-%m-%d").to_dict()
    bj_old_codes = {t[:6] for t in bj_old["ticker"].unique()}
    sina_bse = fetch_sina_bse_list()
    all_bse_codes = sorted(bj_old_codes | set(sina_bse.keys()))
    print(f"[BSE] union codes={len(all_bse_codes)} (old={len(bj_old_codes)}, sina={len(sina_bse)})")

    if os.path.exists(cache_p):
        bj_df = pd.read_parquet(cache_p)
        print(f"[BSE] loaded cached {cache_p}: {bj_df.shape}")
        return bj_df, bj_first_date, sina_bse

    all_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(fetch_one_bse_kline, all_bse_codes):
            all_rows.extend(res)
    bj_df = pd.DataFrame(all_rows)
    bj_df["date"] = pd.to_datetime(bj_df["date"])

    # Cross-check overlap on 2026-09-08 vs bj_daily.parquet
    chk_old = bj_old[bj_old["date"] == "2026-09-08"][["ticker", "close", "amount", "turn"]].rename(
        columns={"close": "old_c", "amount": "old_amt", "turn": "old_turn"}
    )
    chk_new = bj_df[bj_df["date"] == "2026-09-08"][["ticker", "close", "amount", "turn"]]
    m = chk_old.merge(chk_new, on="ticker", how="inner")
    max_cdiff = (m["old_c"] - m["close"]).abs().max()
    max_adiff = ((m["old_amt"] - m["amount"]).abs() / m["old_amt"].clip(lower=1)).max()
    print(f"[BSE Verify 2026-09-08] matched={len(m)}/{len(chk_old)}, max_close_diff={max_cdiff:.4f}, max_amt_rel_diff={max_adiff:.4f}")
    bj_df.to_parquet(cache_p, index=False)
    return bj_df, bj_first_date, sina_bse


def main():
    t0 = time.time()
    bj_df, bj_first_date, sina_bse = build_bse_parquet()

    # Load a_daily + delisted since 2025-01-01, also get full min date per ticker for list_days
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    a_full_dates = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker"])
    first_dt_map = a_full_dates.groupby("ticker")["date"].min().dt.strftime("%Y-%m-%d").to_dict()
    del a_full_dates
    first_dt_map.update({k: min(v, first_dt_map.get(k, v)) for k, v in bj_first_date.items()})

    df_a = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_daily.parquet", columns=cols)
    df_a = df_a[df_a["date"] >= "2025-01-01"].copy()
    df_del = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    df_del = df_del[df_del["date"] >= "2025-01-01"].copy()

    df = pd.concat([df_a, df_del, bj_df[cols]], ignore_index=True)
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["ticker", "date_str"], keep="first")
    df["code"] = df["ticker"].str.slice(0, 6)
    df = df[df["amount"] > 0].copy()  # drop zero-volume suspended days consistently
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    print(f"[Prices] loaded 4-board rows={len(df)}, max_date={df['date_str'].max()}, elapsed={time.time()-t0:.1f}s")

    # Fill first_dt_map for new 2025/2026 IPOs
    cur_min = df.groupby("ticker")["date_str"].min().to_dict()
    for tk, dmin in cur_min.items():
        if tk not in first_dt_map or dmin < first_dt_map[tk]:
            first_dt_map[tk] = dmin
    df["first_date"] = df["ticker"].map(first_dt_map)

    # ST & Name maps
    val = pd.read_parquet(
        f"{BASE}/data/a_valuation_isst_pit_2015_2026.parquet",
        columns=["date", "ticker", "isST", "peTTM_pit", "pbMRQ_pit"],
    )
    val = val[val["date"] >= "2025-01-01"].copy()
    val["date_str"] = val["date"].astype(str).str[:10]
    df = df.merge(val[["date_str", "ticker", "isST", "peTTM_pit", "pbMRQ_pit"]], on=["date_str", "ticker"], how="left")
    # Forward-fill PIT isST for 2026-11-27..2026-12-02 + st_universe fallback
    df["isST"] = df.groupby("ticker")["isST"].ffill()
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    df["is_st"] = (df["isST"].fillna(0) == 1) | df["code"].isin(st_u)

    name_map = dict(sina_bse)
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2025-10-01' ORDER BY pub_datetime_cst"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()
    conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zt_df = pd.read_sql_query("SELECT * FROM zt_micro_tape WHERE trade_date >= '2025-10-01'", conn_z)
    conn_z.close()
    for _, r in zt_df.sort_values("trade_date").iterrows():
        if r["sec_code"] and r["sec_name"]:
            name_map[str(r["sec_code"]).zfill(6)] = r["sec_name"]
    df["name"] = df["code"].map(name_map).fillna("")
    df["is_st"] = df["is_st"] | df["name"].str.contains("ST|退", na=False)

    # Board classification
    c2 = df["code"].str.slice(0, 2)
    df["board"] = np.select(
        [c2 == "00", c2 == "60", c2.isin(["30", "68"]), c2.isin(["92", "83", "87", "43"])],
        ["SZ10", "SH10", "20cm", "30cm_BJ"],
        default="OTHER",
    )
    df = df[df["board"] != "OTHER"].copy()

    # Exact QFQ adjusted prices and effective daily limit prices
    qf = df["qfq_factor"].replace(0, np.nan).fillna(1.0)
    df["adj_open"] = df["open"] / qf
    df["adj_high"] = df["high"] / qf
    df["adj_low"] = df["low"] / qf

    g = df.groupby("ticker", sort=False)
    df["bar_idx"] = g.cumcount()
    df["list_days"] = (pd.to_datetime(df["date_str"]) - pd.to_datetime(df["first_date"])).dt.days
    df["prev_adj_close"] = g["adj_close"].shift(1)
    df["prev_close_eff"] = df["prev_adj_close"] * qf
    df["ret_1d"] = df["adj_close"] / df["prev_adj_close"] - 1.0
    df["open_pct"] = df["adj_open"] / df["prev_adj_close"] - 1.0
    df["high_pct"] = df["adj_high"] / df["prev_adj_close"] - 1.0
    df["low_pct"] = df["adj_low"] / df["prev_adj_close"] - 1.0

    # Limit ratios: 1.30 for BJ, 1.20 for 20cm, 1.10 for SH10/SZ10 (all non-ST; IPO first 5 days no limit excluded from ZT streak!)
    df["limit_ratio"] = np.select(
        [df["board"] == "30cm_BJ", df["board"] == "20cm"],
        [1.30, 1.20],
        default=1.10,
    )
    df["zt_price_eff"] = np.floor(df["prev_close_eff"] * df["limit_ratio"] * 100.0 + 0.5) / 100.0
    df["dt_price_eff"] = np.floor(df["prev_close_eff"] * (2.0 - df["limit_ratio"]) * 100.0 + 0.5) / 100.0
    min_zt_ret = np.select(
        [df["board"] == "30cm_BJ", df["board"] == "20cm"],
        [0.285, 0.190],
        default=0.092,
    )
    df["is_new_ipo_5d"] = df["list_days"] <= 10
    df["is_zt"] = (
        (~df["is_st"])
        & (~df["is_new_ipo_5d"])
        & (df["close"] > 0)
        & (df["prev_close_eff"] > 0)
        & (df["close"] >= df["zt_price_eff"] - 0.011)
        & (df["ret_1d"] >= min_zt_ret)
    )
    df["is_yizi_zt"] = df["is_zt"] & (df["open"] >= df["zt_price_eff"] - 0.011) & (df["low"] >= df["zt_price_eff"] - 0.011)
    df["hit_zt"] = (
        (~df["is_st"])
        & (~df["is_new_ipo_5d"])
        & (df["high"] > 0)
        & (df["prev_close_eff"] > 0)
        & (df["high"] >= df["zt_price_eff"] - 0.011)
        & (df["high_pct"] >= min_zt_ret)
    )
    df["is_dt"] = (
        (~df["is_st"])
        & (~df["is_new_ipo_5d"])
        & (df["close"] > 0)
        & (df["prev_close_eff"] > 0)
        & (df["close"] <= df["dt_price_eff"] + 0.011)
    )
    df["is_yizi_dt"] = df["is_dt"] & (df["open"] <= df["dt_price_eff"] + 0.011) & (df["high"] <= df["dt_price_eff"] + 0.011)

    # Consecutive ZT streak
    streaks = np.zeros(len(df), dtype=np.int32)
    tks = df["ticker"].values
    iszts = df["is_zt"].values
    cur_tk, cur_s = None, 0
    for i in range(len(df)):
        if tks[i] != cur_tk:
            cur_tk = tks[i]
            cur_s = 0
        cur_s = cur_s + 1 if iszts[i] else 0
        streaks[i] = cur_s
    df["streak"] = streaks

    # Rolling windows (using 2025 full year warm-up)
    g = df.groupby("ticker", sort=False)
    for w in [3, 5, 10, 20, 40, 60, 120, 250]:
        if w in [5, 10, 20, 60, 120, 250]:
            df[f"ma{w}"] = g["adj_close"].transform(lambda s: s.rolling(w, min_periods=w).mean())
        if w in [3, 5, 10, 20, 40, 60]:
            df[f"ret_{w}d"] = df["adj_close"] / g["adj_close"].shift(w) - 1.0
    df["prev_high_250d"] = g["adj_high"].transform(lambda s: s.shift(1).rolling(250, min_periods=60).max())
    df["prev_high_60d"] = g["adj_high"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).max())
    df["low_20d"] = g["adj_low"].transform(lambda s: s.rolling(20, min_periods=5).min())
    df["low_60d"] = g["adj_low"].transform(lambda s: s.rolling(60, min_periods=15).min())
    df["amt_yi"] = df["amount"] / 1e8
    df["amt5_yi"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=2).mean())
    df["amt20_yi"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["amt_ratio20"] = df["amt_yi"] / df["amt20_yi"].replace(0, np.nan)
    df["turn_pct"] = df["turn"] * 100.0
    df["float_mv_yi"] = df["close"] * df["oshare"] / 1e8
    df["zt_cnt_10d"] = g["is_zt"].transform(lambda s: s.rolling(10, min_periods=1).sum())
    df["zt_cnt_20d"] = g["is_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    df["zt_cnt_40d"] = g["is_zt"].transform(lambda s: s.rolling(40, min_periods=1).sum())
    df["hit_zt_cnt_20d"] = g["hit_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())

    # LHB merge (using lhb_buy & lhb_sell up to 2026-12-02!)
    lhb_dir = f"{BASE}/backtest/2026-10-20-lhasa"
    lb = pd.read_parquet(f"{lhb_dir}/lhb_buy.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
    ls = pd.read_parquet(f"{lhb_dir}/lhb_sell.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] >= "2025-11-01"].copy()
    lhb["code"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb = lhb.drop_duplicates(subset=["date_str", "code", "OPERATEDEPT_NAME", "BUY", "SELL"])
    lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].str.contains("机构专用", na=False)
    lhb["is_lasa"] = lhb["OPERATEDEPT_NAME"].str.contains("拉萨", na=False)
    lhb_day = lhb.groupby(["date_str", "code"]).agg(
        lhb_net_yi=("NET", lambda s: s.sum() / 1e8),
        lhb_inst_net_yi=("NET", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
        lhb_inst_buy_yi=("BUY", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
        lhb_lasa_buy_yi=("BUY", lambda s: s[lhb.loc[s.index, "is_lasa"]].sum() / 1e8),
    ).reset_index()
    lhb_day["on_lhb"] = 1
    df = df.merge(lhb_day, on=["date_str", "code"], how="left")
    df["on_lhb"] = df["on_lhb"].fillna(0).astype(int)

    # Filter to >= 2025-11-01 for compact fast research parquet
    df_out = df[df["date_str"] >= "2025-11-01"].reset_index(drop=True)
    out_pq = f"{OUT}/full_a_enriched_202511_202612.parquet"
    df_out.to_parquet(out_pq, index=False)
    print(f"[Done] saved {out_pq}: shape={df_out.shape}, boards={df_out['board'].value_counts().to_dict()}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
