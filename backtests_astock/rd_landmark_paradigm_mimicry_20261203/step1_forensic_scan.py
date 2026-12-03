#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_forensic_scan.py
Forensic audit of 2026 A-share landmark winners across 3 phases:
  Phase 1: 2026-04-01 .. 2026-06-30 (e.g., 300308.SZ 中际旭创 & trend/tech leaders)
  Phase 2: 2026-07-01 .. 2026-10-31 (e.g., 600664.SH 哈药股份 / 600127.SH 金健米业 & 5-board cycle + SH vs SZ regulatory divergence)
  Phase 3: 2026-11-01 .. 2026-12-02 (e.g., 002242.SZ 九阳股份 & current Top leaders)
Strictly PIT, read-only SQLite, zero yfinance.
"""
import json
import math
import os
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 violation"

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"
os.makedirs(OUT, exist_ok=True)


def load_names_and_st():
    # PIT isST from valuation parquet up to 2026-11-26 + st_universe.json + zt_micro_tape + cninfo
    val = pd.read_parquet(
        f"{BASE}/data/a_valuation_isst_pit_2015_2026.parquet",
        columns=["date", "ticker", "isST", "float_mv_yi", "total_mv_yi"],
    )
    val = val[val["date"] >= "2025-09-01"].copy()
    val["code"] = val["ticker"].str.slice(0, 6)

    # Stock name map from cninfo_notices & zt_micro_tape & kpl_plates
    name_map = {}
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute(
        "SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"
    ):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()

    conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, continuous_plate_tag, board_count, open_board_count, plate_name, reason_desc "
        "FROM zt_micro_tape WHERE trade_date >= '2025-10-01'",
        conn_z,
    )
    conn_z.close()
    for _, r in zt_df.sort_values("trade_date").iterrows():
        name_map[str(r["sec_code"]).zfill(6)] = r["sec_name"]

    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    return val, zt_df, name_map, st_u


def load_prices():
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    df = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_daily.parquet", columns=cols)
    df = df[df["date"] >= "2025-09-01"].copy()
    delist = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    delist = delist[delist["date"] >= "2025-09-01"].copy()
    if len(delist) > 0:
        df = pd.concat([df, delist], ignore_index=True)
        df = df.drop_duplicates(subset=["ticker", "date"], keep="first")

    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    df["code"] = df["ticker"].str.slice(0, 6)
    df = df[df["code"].str.startswith(("00", "30", "60", "68"))].copy()
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)

    # Adjusted OHLC for exact multi-day return calculations across ex-div dates
    qf = df["qfq_factor"].replace(0, np.nan).fillna(1.0)
    df["adj_open"] = df["open"] / qf
    df["adj_high"] = df["high"] / qf
    df["adj_low"] = df["low"] / qf

    g = df.groupby("ticker", sort=False)
    df["prev_adj_close"] = g["adj_close"].shift(1)
    df["prev_close_raw"] = g["close"].shift(1)
    df["prev_qf"] = g["qfq_factor"].shift(1)
    # Effective prev close in today's raw price basis (handles ex-dividend cleanly)
    df["prev_close_eff"] = df["prev_adj_close"] * qf
    df["ret_1d"] = df["adj_close"] / df["prev_adj_close"] - 1.0
    df["open_pct"] = df["adj_open"] / df["prev_adj_close"] - 1.0
    df["high_pct"] = df["adj_high"] / df["prev_adj_close"] - 1.0

    # Limit ratio: 20cm for 300/301/688/689, else 10cm
    is_20 = df["code"].str.startswith(("30", "68"))
    df["limit_ratio"] = np.where(is_20, 1.20, 1.10)
    df["zt_price_eff"] = np.floor(df["prev_close_eff"] * df["limit_ratio"] * 100.0 + 0.5) / 100.0
    df["dt_price_eff"] = np.floor(df["prev_close_eff"] * (2.0 - df["limit_ratio"]) * 100.0 + 0.5) / 100.0
    df["is_zt"] = (df["close"] > 0) & (df["prev_close_eff"] > 0) & (df["close"] >= df["zt_price_eff"] - 0.005) & (df["ret_1d"] >= np.where(is_20, 0.19, 0.092))
    df["is_yizi_zt"] = df["is_zt"] & (df["open"] >= df["zt_price_eff"] - 0.005) & (df["low"] >= df["zt_price_eff"] - 0.005)
    df["hit_zt"] = (df["high"] > 0) & (df["prev_close_eff"] > 0) & (df["high"] >= df["zt_price_eff"] - 0.005)
    df["is_dt"] = (df["close"] > 0) & (df["prev_close_eff"] > 0) & (df["close"] <= df["dt_price_eff"] + 0.005)

    # Moving averages & rolling returns
    for w in [5, 10, 20, 40, 60]:
        df[f"ma{w}"] = g["adj_close"].transform(lambda s: s.rolling(w, min_periods=w).mean())
        df[f"ret_{w}d"] = df["adj_close"] / g["adj_close"].shift(w) - 1.0
    df["amt_yi"] = df["amount"] / 1e8
    df["amt20_yi"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["float_mv_yi"] = df["close"] * df["oshare"] / 1e8
    return df


def compute_consecutive_zt(df, st_map_by_date, st_u):
    # Compute exact consecutive ZT streak per ticker (trading days in df; no reset across suspension if ticker has no bars while suspended, which matches merged_final.csv README!)
    # Wait: verify whether a_daily drops suspended days -> yes, parquet only has trading bars!
    streaks = np.zeros(len(df), dtype=np.int32)
    codes = df["code"].values
    dates = df["date_str"].values
    iszt = df["is_zt"].values
    tickers = df["ticker"].values
    cur_tk = None
    cur_st = 0
    for i in range(len(df)):
        if tickers[i] != cur_tk:
            cur_tk = tickers[i]
            cur_st = 0
        # Check ST
        is_st = st_map_by_date.get((dates[i], codes[i]), None)
        if is_st is None:
            is_st = 1 if codes[i] in st_u else 0
        if is_st == 1:
            cur_st = 0
        elif iszt[i]:
            cur_st += 1
        else:
            cur_st = 0
        streaks[i] = cur_st
    df["streak"] = streaks
    return df


def inspect_target(df, zt_df, name_map, ticker, start_d, end_d):
    sub = df[(df["ticker"] == ticker) & (df["date_str"] >= start_d) & (df["date_str"] <= end_d)].copy()
    if len(sub) == 0:
        return None
    zsub = zt_df[zt_df["sec_code"] == ticker[:6]].set_index("trade_date")
    c0 = sub.iloc[0]["adj_close"]
    c_end = sub.iloc[-1]["adj_close"]
    hi_idx = sub["adj_high"].idxmax()
    lo_idx = sub["adj_low"].idxmin()
    lo_row = sub.loc[lo_idx]
    hi_row = sub.loc[hi_idx]
    # Run-up from low to subsequent high
    sub_after_lo = sub[sub["date_str"] >= lo_row["date_str"]]
    hi_after_lo = sub_after_lo.loc[sub_after_lo["adj_high"].idxmax()]
    # MA5/MA10/MA20 violation stats during runup
    runup_df = sub[(sub["date_str"] >= lo_row["date_str"]) & (sub["date_str"] <= hi_after_lo["date_str"])]
    above_ma5 = (runup_df["adj_close"] >= runup_df["ma5"]).mean() if len(runup_df) else np.nan
    above_ma10 = (runup_df["adj_close"] >= runup_df["ma10"]).mean() if len(runup_df) else np.nan
    above_ma20 = (runup_df["adj_close"] >= runup_df["ma20"]).mean() if len(runup_df) else np.nan
    return {
        "ticker": ticker,
        "name": name_map.get(ticker[:6], ""),
        "period": f"{start_d}..{end_d}",
        "bars": len(sub),
        "start_close": round(float(c0), 3),
        "end_close": round(float(c_end), 3),
        "period_ret_pct": round((c_end / c0 - 1) * 100, 2),
        "low_date": lo_row["date_str"],
        "low_adj": round(float(lo_row["adj_low"]), 3),
        "subseq_high_date": hi_after_lo["date_str"],
        "subseq_high_adj": round(float(hi_after_lo["adj_high"]), 3),
        "low_to_high_pct": round((hi_after_lo["adj_high"] / lo_row["adj_low"] - 1) * 100, 2),
        "max_20d_ret_pct": round(float(sub["ret_20d"].max() * 100), 2),
        "max_20d_date": sub.loc[sub["ret_20d"].idxmax(), "date_str"] if sub["ret_20d"].notna().any() else "",
        "max_40d_ret_pct": round(float(sub["ret_40d"].max() * 100), 2),
        "max_60d_ret_pct": round(float(sub["ret_60d"].max() * 100), 2),
        "zt_days": int(sub["is_zt"].sum()),
        "max_streak": int(sub["streak"].max()),
        "med_amt_yi": round(float(sub["amt_yi"].median()), 2),
        "max_amt_yi": round(float(sub["amt_yi"].max()), 2),
        "med_turn_pct": round(float(sub["turn"].median() * 100), 2),
        "med_float_mv_yi": round(float(sub["float_mv_yi"].median()), 1),
        "runup_above_ma5_pct": round(float(above_ma5 * 100), 1),
        "runup_above_ma10_pct": round(float(above_ma10 * 100), 1),
        "runup_above_ma20_pct": round(float(above_ma20 * 100), 1),
    }


def phase_top_winners(df, name_map, st_u, st_map_by_date, start_d, end_d, min_med_amt_yi=1.0):
    sub = df[(df["date_str"] >= start_d) & (df["date_str"] <= end_d)].copy()
    # Filter non-ST on latest date in period
    sub["is_st_tmp"] = sub["code"].isin(st_u)
    sub = sub[~sub["is_st_tmp"]].copy()

    # For each ticker: period start->end, low->subseq_high, max_20d, max_streak, avg_amt_yi, board_type
    rows = []
    for tk, g in sub.groupby("ticker"):
        if len(g) < 5:
            continue
        med_amt = float(g["amt_yi"].median())
        if med_amt < min_med_amt_yi:
            continue
        c0 = float(g.iloc[0]["prev_adj_close"]) if pd.notna(g.iloc[0]["prev_adj_close"]) else float(g.iloc[0]["adj_close"])
        c1 = float(g.iloc[-1]["adj_close"])
        # low to subseq high inside window
        vals_lo = g["adj_low"].values
        vals_hi = g["adj_high"].values
        # O(N) max runup from running min
        min_so_far = vals_lo[0]
        min_idx = 0
        best_run = 0.0
        best_lo_i, best_hi_i = 0, 0
        for idx in range(len(g)):
            if vals_lo[idx] < min_so_far:
                min_so_far = vals_lo[idx]
                min_idx = idx
            if min_so_far > 0:
                r = vals_hi[idx] / min_so_far - 1.0
                if r > best_run:
                    best_run = r
                    best_lo_i = min_idx
                    best_hi_i = idx
        c6 = tk[:6]
        board = "20cm" if c6.startswith(("30", "68")) else ("SH10" if c6.startswith("60") else "SZ10")
        rows.append({
            "ticker": tk,
            "name": name_map.get(c6, ""),
            "board": board,
            "period_ret_pct": round((c1 / c0 - 1) * 100, 1) if c0 > 0 else 0.0,
            "runup_pct": round(best_run * 100, 1),
            "runup_window": f"{g.iloc[best_lo_i]['date_str'][5:]}->{g.iloc[best_hi_i]['date_str'][5:]}",
            "max_20d_pct": round(float(g["ret_20d"].max() * 100), 1) if g["ret_20d"].notna().any() else 0.0,
            "max_10d_pct": round(float(g["ret_10d"].max() * 100), 1) if g["ret_10d"].notna().any() else 0.0,
            "zt_days": int(g["is_zt"].sum()),
            "max_streak": int(g["streak"].max()),
            "med_amt_yi": round(med_amt, 2),
            "max_amt_yi": round(float(g["amt_yi"].max()), 2),
            "start_mv_yi": round(float(g.iloc[0]["float_mv_yi"]), 1),
            "end_mv_yi": round(float(g.iloc[-1]["float_mv_yi"]), 1),
        })
    res = pd.DataFrame(rows)
    return res


def main():
    val, zt_df, name_map, st_u = load_names_and_st()
    st_map_by_date = {}
    for _, r in val.iterrows():
        st_map_by_date[(r["date"], r["code"])] = int(r["isST"])

    df = load_prices()
    df = compute_consecutive_zt(df, st_map_by_date, st_u)

    # Save preprocessed 2025-09..2026-12 parquet for fast follow-up scripts
    df.to_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet", index=False)

    # 1. Anatomy of 4 named benchmarks across full 2026 + their specific phases
    targets = [
        ("300308.SZ", "2026-04-01", "2026-06-30"),
        ("300308.SZ", "2026-01-01", "2026-12-02"),
        ("600664.SH", "2026-07-01", "2026-10-31"),
        ("600664.SH", "2026-01-01", "2026-12-02"),
        ("600127.SH", "2026-07-01", "2026-10-31"),
        ("600127.SH", "2026-01-01", "2026-12-02"),
        ("002242.SZ", "2026-10-01", "2026-12-02"),
        ("002242.SZ", "2026-11-01", "2026-12-02"),
    ]
    print("=== 1. NAMED LANDMARK BENCHMARKS ANATOMY ===")
    anat = []
    for tk, sd, ed in targets:
        r = inspect_target(df, zt_df, name_map, tk, sd, ed)
        if r:
            anat.append(r)
    print(pd.DataFrame(anat).to_string())

    # 2. Daily trading path during key surges of 300308, 600664, 600127, 002242
    print("\n=== 2. SURGE TIMELINES (ZT & BIG DAYS) ===")
    for tk, sd, ed in [
        ("300308.SZ", "2026-03-15", "2026-07-15"),
        ("600664.SH", "2026-07-01", "2026-10-31"),
        ("600127.SH", "2026-07-01", "2026-10-31"),
        ("002242.SZ", "2026-09-20", "2026-12-02"),
    ]:
        sub = df[(df["ticker"] == tk) & (df["date_str"] >= sd) & (df["date_str"] <= ed)]
        big = sub[(sub["ret_1d"].abs() >= 0.07) | (sub["is_zt"]) | (sub["streak"] >= 1)]
        print(f"\n-- {tk} {name_map.get(tk[:6], '')} ({sd}..{ed}) big/ZT days (total_bars={len(sub)}) --")
        cols = ["date_str", "open", "close", "ret_1d", "turn", "amt_yi", "streak", "is_yizi_zt", "ret_20d"]
        tmp = big[cols].copy()
        tmp["ret_1d"] = (tmp["ret_1d"] * 100).round(2)
        tmp["turn"] = (tmp["turn"] * 100).round(2)
        tmp["amt_yi"] = tmp["amt_yi"].round(2)
        tmp["ret_20d"] = (tmp["ret_20d"] * 100).round(1)
        print(tmp.to_string(index=False))

    # 3. Full market top winners in all 3 phases
    phases = [
        ("Phase1_202604_06", "2026-04-01", "2026-06-30"),
        ("Phase2_202607_10", "2026-07-01", "2026-10-31"),
        ("Phase3_202611_12", "2026-11-01", "2026-12-02"),
    ]
    phase_res = {}
    for pname, sd, ed in phases:
        res = phase_top_winners(df, name_map, st_u, st_map_by_date, sd, ed, min_med_amt_yi=1.0)
        res.to_csv(f"{OUT}/{pname}_winners.csv", index=False)
        phase_res[pname] = res
        print(f"\n=== 3A. {pname} TOP 15 BY RUNUP_PCT (med_amt>=1yi) ===")
        print(res.sort_values("runup_pct", ascending=False).head(15).to_string(index=False))
        print(f"\n=== 3B. {pname} TOP 12 LARGE/TREND (med_amt>=15yi) BY RUNUP_PCT ===")
        print(res[res["med_amt_yi"] >= 15.0].sort_values("runup_pct", ascending=False).head(12).to_string(index=False))
        print(f"\n=== 3C. {pname} TOP 15 BY MAX_STREAK ===")
        print(res[res["max_streak"] >= 4].sort_values(["max_streak", "runup_pct"], ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
