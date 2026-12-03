#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
cross_strategy_mutual_feed.py — Compute strictly PIT (<= T-1) cross-strategy
mutual-feeding signals across:
  - Lianban Ladder (1to2/2to3 promotion rates, max board, same-theme promo>=2)
  - High Dragon Break (yesterday >=4B break / nuke counts, same-theme high break)
  - 20cm Ecosystem (yesterday 20cm ZT count, 5d avg, T-2->T-1 open premium, same-theme 20cm ZT)
  - Fangong Window (within 1..5 trading days after T0_TAPE reversal day)
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from pit_data_loader import load_daily_zt_ledger
from theme_config import CACHE_DIR, SIM, ZT_DB

A_DAILY = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELIST = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
HD_PQ = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/cand_high_dragon.parquet"

T0_TAPE_DATES = [
    "2022-03-16", "2022-04-27", "2022-10-12", "2022-11-01", "2022-11-29",
    "2023-07-25", "2023-12-28", "2024-02-08", "2024-02-29", "2024-04-17",
    "2024-07-31", "2024-09-24", "2024-10-14", "2024-11-05", "2025-01-14",
    "2026-04-08", "2026-11-04",
]


def build_cross_strategy_signals() -> pd.DataFrame:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "trades_with_uts.parquet")
    daily, _, trd_dates = load_daily_zt_ledger()
    d2i = {d: i for i, d in enumerate(trd_dates)}

    # 1. Load 20cm (300/688) daily ZT & next-day open premium from a_daily + a_delisted_daily
    cols = ["date", "ticker", "open", "close", "adj_close"]
    p1 = pd.read_parquet(A_DAILY, columns=cols, filters=[("date", ">=", pd.Timestamp("2020-12-20"))])
    p2 = pd.read_parquet(A_DELIST, columns=cols, filters=[("date", ">=", pd.Timestamp("2020-12-20"))])
    px = pd.concat([p1, p2], ignore_index=True)
    px["c6"] = px["ticker"].astype(str).str[:6]
    px = px[px["c6"].str.startswith(("300", "301", "688"))].copy()
    px["dt"] = px["date"].dt.strftime("%Y-%m-%d")
    px = px.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"]).reset_index(drop=True)
    g = px.groupby("c6", sort=False)
    px["prev_ac"] = g["adj_close"].shift(1)
    px["adj_o"] = px["open"] * (px["adj_close"] / px["close"].where(px["close"] > 0, np.nan))
    px["ret"] = px["adj_close"] / px["prev_ac"] - 1.0
    px["op_ret"] = px["adj_o"] / px["prev_ac"] - 1.0
    px["is_zt20"] = px["ret"] >= 0.193
    px["prev_zt20"] = g["is_zt20"].shift(1).fillna(False)

    zt20_by_dt = defaultdict(set)
    zt20_prem_by_dt = {}
    for dt_s, grp in px.groupby("dt", sort=True):
        z = grp[grp["is_zt20"]]
        if not z.empty:
            zt20_by_dt[dt_s] = set(z["c6"])
        pz = grp[grp["prev_zt20"] & grp["op_ret"].notna()]
        zt20_prem_by_dt[dt_s] = float(pz["op_ret"].mean()) if not pz.empty else np.nan
    del px, p1, p2

    # 2. High dragon break & nuke counts per D1 date (from cand_high_dragon.parquet)
    hd = pd.read_parquet(HD_PQ, columns=["buy_date", "code", "prev_streak", "is_zt_today", "pct"])
    hd_brk = hd[(~hd["is_zt_today"]) & (hd["prev_streak"] >= 4)].copy()
    hd_brk_cnt = hd_brk.groupby("buy_date").size().to_dict()
    hd_nuke_cnt = hd_brk[hd_brk["pct"] <= -0.08].groupby("buy_date").size().to_dict()
    hd_brk_all3 = hd[~hd["is_zt_today"]].groupby("buy_date")["code"].apply(lambda s: set(s.astype(str).str.zfill(6))).to_dict()

    # 3. Daily board counts & theme tags from daily_zt_ledger
    b1_cnt, b2_cnt, b3_cnt, max_b_map, zt_tot_map = {}, {}, {}, {}, {}
    theme_promo2 = defaultdict(Counter)
    theme_20cm = defaultdict(Counter)
    theme_hd_brk = defaultdict(Counter)
    for dt in trd_dates:
        mp = daily[dt]
        c1 = c2 = c3 = mx = 0
        brk3 = hd_brk_all3.get(dt, set())
        z20_set = zt20_by_dt.get(dt, set())
        for c6, info in mp.items():
            b = info["board"]
            if b > mx: mx = b
            if b == 1: c1 += 1
            elif b == 2: c2 += 1
            elif b >= 3: c3 += 1
            for f in info["fine"]:
                if b >= 2:
                    theme_promo2[dt][f] += 1
                if c6 in z20_set or c6.startswith(("300", "301", "688")):
                    theme_20cm[dt][f] += 1
        # Also map yesterday's high-dragon breaks to their latest KPL fine tags (< dt or on dt-1)
        b1_cnt[dt], b2_cnt[dt], b3_cnt[dt], max_b_map[dt], zt_tot_map[dt] = c1, c2, c3, mx, len(mp)
        # Check stocks in brk3 using previous day's ZT ledger tags
        ti = d2i[dt]
        if ti > 0:
            prev_mp = daily[trd_dates[ti - 1]]
            for c6 in brk3:
                if c6 in prev_mp:
                    for f in prev_mp[c6]["fine"]:
                        theme_hd_brk[dt][f] += 1

    t0_indices = [d2i[d] for d in T0_TAPE_DATES if d in d2i]

    cs_rows = []
    for r in df.itertuples(index=False):
        bd = r.buy_date
        bi = d2i.get(bd)
        if bi is None or bi < 2:
            cs_rows.append({})
            continue
        ptd = trd_dates[bi - 1]
        ptd2 = trd_dates[bi - 2]
        promo12 = b2_cnt.get(ptd, 0) / max(b1_cnt.get(ptd2, 1), 1)
        promo23 = b3_cnt.get(ptd, 0) / max(b2_cnt.get(ptd2, 1), 1)
        z20_5d = float(np.mean([len(zt20_by_dt.get(trd_dates[k], set())) for k in range(max(0, bi - 5), bi)]))
        in_fg_5d = int(any(1 <= (bi - t0i) <= 5 for t0i in t0_indices))

        fine_list = [f for f in str(r.fine_themes).split("|") if f]
        st_promo2 = sum(theme_promo2[ptd].get(f, 0) for f in fine_list)
        st_20cm = sum(theme_20cm[ptd].get(f, 0) for f in fine_list)
        st_hd_brk = sum(theme_hd_brk[ptd].get(f, 0) for f in fine_list)

        cs_rows.append({
            "cs_mkt_max_board_t1": max_b_map.get(ptd, 0),
            "cs_mkt_zt_cnt_t1": zt_tot_map.get(ptd, 0),
            "cs_mkt_promo_1to2_t1": round(promo12, 4),
            "cs_mkt_promo_2to3_t1": round(promo23, 4),
            "cs_high_brk_cnt_t1": int(hd_brk_cnt.get(ptd, 0)),
            "cs_high_nuke_cnt_t1": int(hd_nuke_cnt.get(ptd, 0)),
            "cs_20cm_zt_cnt_t1": len(zt20_by_dt.get(ptd, set())),
            "cs_20cm_zt_5d_t1": round(z20_5d, 2),
            "cs_20cm_open_prem_t1": zt20_prem_by_dt.get(ptd, np.nan),
            "cs_in_fangong_5d": in_fg_5d,
            "cs_same_theme_promo2_t1": int(st_promo2 > 0),
            "cs_same_theme_20cm_zt_t1": int(st_20cm > 0),
            "cs_same_theme_hd_brk_t1": int(st_hd_brk > 0),
        })

    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(cs_rows)], axis=1)
    out.to_parquet(CACHE_DIR / "trades_with_mutual_feed.parquet", index=False)
    print(f"[Cross-Strategy Mutual Feed DONE in {time.time() - t0:.1f}s] Saved -> trades_with_mutual_feed.parquet", flush=True)
    return out


if __name__ == "__main__":
    build_cross_strategy_signals()
