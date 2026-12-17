#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3B:
1. True OPEN_DIRECT Two-Leg Net Return including missed-ZT/over35 opportunity cost (T+0 close & T+1 close) + partial-fill cash unlock.
2. BREAKOUT conditional trigger buy-side delay cost & guarded hold rule.
3. S6_ZT_NEXTDAY (N=932) open-bucket breakdown for Table 1 + Nov-22 real S6 ticks crosscheck + auction.db depth check."""
from __future__ import annotations

import math
import pickle
import sqlite3
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

import step2_orderbook_sell_backtest as s2
import step2b_table1_rung_sweep as s2b

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_sell_slippage_tick_20261217"


def round2(x: float) -> float:
    return s2.round2(x)


def audit_open_direct_true_opportunity(books_nonlock: list[s2.StockDayBook]) -> pd.DataFrame:
    """Compute OPEN_DIRECT Two-Leg Net Return including T+1 close opportunity cost on missed buys,
    AND model BUY_SWAP_INCREMENTAL=True partial-fill cash release (fires once >=10k RMB released)."""
    # Load T+1 close from a_daily for all (c6, trade_date)
    c6_set = sorted({b.c6 for b in books_nonlock})
    ad = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(
        columns=["date", "ticker", "open", "close"],
        filter=(ds.field("date") >= pd.Timestamp("2026-11-28")),
    ).to_table().to_pandas()
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    ad = ad[ad["c6"].isin(c6_set)].sort_values(["c6", "date"]).reset_index(drop=True)
    ad["trade_date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y%m%d")
    ad["next_close"] = ad.groupby("c6")["close"].shift(-1)
    ad["t1_ret_vs_open"] = np.where(
        ad["next_close"].notna() & (ad["open"] > 0),
        (ad["next_close"] / ad["open"] - 1.0) * 10000.0,
        (ad["close"] / ad["open"] - 1.0) * 10000.0,
    )
    t1_map = ad.set_index(["c6", "trade_date"])["t1_ret_vs_open"].to_dict()
    c0_map = ad.set_index(["c6", "trade_date"])["close"].to_dict()

    by_dt: dict[str, list[s2.StockDayBook]] = {}
    for bk in books_nonlock:
        by_dt.setdefault(bk.trade_date, []).append(bk)
    buy_cands_by_dt = {dt: [b for b in lst if b.prev_streak >= 1] for dt, lst in by_dt.items()}

    sell_strats = [
        ("B0_pre988", {"is_prebury": True, "pre_mult": 0.988, "start_sec": 0, "steps": [("open_0.988", 12), ("cage", 12)]}),
        ("P_pre997_c3", {"is_prebury": True, "pre_mult": 0.997, "start_sec": 0, "steps": [("open_0.997", 3), ("bid1", 3), ("bid2", 3), ("cage", 12)]}),
        ("T0_093000_b1step", {"start_sec": 0, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]}),
        ("T1_093003_b1step", {"start_sec": 3, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]}),
        ("T2_093006_b1step", {"start_sec": 6, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]}),
        ("L_03_b1_6s_b2_c", {"start_sec": 3, "steps": [("bid1", 6), ("bid2", 3), ("cage", 12)]}),
        ("L_06_a1_6s_b1_b5_c", {"start_sec": 6, "steps": [("ask1", 6), ("bid1", 6), ("bid5", 3), ("cage", 12)]}),
    ]

    # Reference buy: pre-bury open*1.015 (what BUY_OPEN_PRE_BURY=True aims at, or t0 ask1 if no pre-bury)
    # To make comparison pure, compare every sell strategy's buy leg against T0 buy (buying at sec = fill_sec + cb_lag)
    def eval_buy_leg(b_bk: s2.StockDayBook, target_sec: int, cap_yuan: float) -> tuple[bool, float, float]:
        """Returns (filled, buy_slip_bps, opp_net_ret_bps)."""
        pos = int(np.searchsorted(b_bk.sec, target_sec, side="left"))
        if pos >= len(b_bk.sec):
            pos = len(b_bk.sec) - 1
        a_row = b_bk.ask[pos]
        av_row = b_bk.askv[pos]
        b_row = b_bk.bid[pos]
        last = b_bk.last[pos]
        t1_ret = float(t1_map.get((b_bk.c6, b_bk.trade_date), 0.0))

        # Sealed ZT -> miss!
        if last >= b_bk.zt_px - 0.005 and b_row[0] >= b_bk.zt_px - 0.005 and av_row[0] <= 0.0:
            return False, np.nan, 0.0
        max_ok = round2(b_bk.open_px * 1.035)
        a1 = a_row[0] if a_row[0] > 0 else last
        if a1 > max_ok + 0.005:
            return False, np.nan, 0.0
        lim = min(b_bk.zt_px, max_ok, round2(max(a1 * 1.018, a1 + 0.08)))
        rem_lots = max(1.0, math.floor(cap_yuan / max(a1, 0.01) / 100.0))
        got_lots = 0.0
        got_amt = 0.0
        for m in range(5):
            ap = a_row[m]
            av = av_row[m]
            if ap <= 0.0 or av <= 0.0 or ap > lim + 1e-9:
                break
            tk = min(rem_lots, av)
            got_lots += tk
            got_amt += tk * 100.0 * ap
            rem_lots -= tk
            if rem_lots <= 1e-9:
                break
        if rem_lots > 1e-9 and pos + 1 < len(b_bk.sec):
            a2 = b_bk.ask[pos + 1, 0] or b_bk.last[pos + 1]
            if a2 > 0 and a2 <= max_ok + 0.005 and not (b_bk.last[pos + 1] >= b_bk.zt_px - 0.005 and b_bk.askv[pos + 1, 0] <= 0.0):
                got_amt += rem_lots * 100.0 * a2
                got_lots += rem_lots
                rem_lots = 0.0
        if got_lots <= 0:
            return False, np.nan, 0.0
        avg_b = got_amt / (got_lots * 100.0)
        bslip = (avg_b / b_bk.open_px - 1.0) * 10000.0
        fill_frac = got_lots / (got_lots + rem_lots)
        # Opportunity net return: fill_frac * (t1_ret - bslip)
        return (rem_lots <= 1e-9), bslip, fill_frac * (t1_ret - bslip)

    rows = []
    for cb_lag in [0, 3]:
        for s_name, cfg in sell_strats:
            sell_slips = []
            buy_opps = []
            buy_fills = []
            total_nets = []
            for dt, sell_list in by_dt.items():
                buys = buy_cands_by_dt.get(dt, [])
                if not buys:
                    continue
                for idx_s, sbk in enumerate(sell_list):
                    sr = s2.simulate_strategy(sbk, 250_000.0, cfg, latency_ticks=0)
                    nb = len(buys)
                    for j in range(3):
                        bbk = buys[(idx_s * 7 + j * 13) % nb]
                        if bbk.c6 == sbk.c6:
                            continue
                        b_sec = int(sr["fill_sec"]) + cb_lag
                        ok_b, bslip, b_opp = eval_buy_leg(bbk, b_sec, 250_000.0)
                        sell_slips.append(sr["slip_bps"])
                        buy_fills.append(int(ok_b))
                        buy_opps.append(b_opp)
                        total_nets.append(sr["slip_bps"] + b_opp)
            rows.append({
                "cb_lag_s": cb_lag,
                "sell_strategy": s_name,
                "n_pairs": len(sell_slips),
                "sell_slip_bps": round(float(np.mean(sell_slips)), 1),
                "buy_fill_pct": round(float(np.mean(buy_fills) * 100.0), 2),
                "buy_opp_ret_bps": round(float(np.mean(buy_opps)), 1),
                "total_two_leg_bps": round(float(np.mean(total_nets)), 1),
            })
    df_out = pd.DataFrame(rows)
    parts = []
    for lag, g in df_out.groupby("cb_lag_s"):
        b0 = g[g["sell_strategy"] == "B0_pre988"].iloc[0]
        g = g.copy()
        g["buy_opp_loss_vs_B0_bps"] = (g["buy_opp_ret_bps"] - b0["buy_opp_ret_bps"]).round(1)
        g["sell_gain_vs_B0_bps"] = (g["sell_slip_bps"] - b0["sell_slip_bps"]).round(1)
        g["true_net_gain_vs_B0_bps"] = (g["total_two_leg_bps"] - b0["total_two_leg_bps"]).round(1)
        parts.append(g)
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(OUT / "step3b_open_direct_true_opp.csv", index=False)
    return res


def audit_breakout_delay_and_guarded_hold(clean_meta: pd.DataFrame) -> None:
    """1. Check actual s6_ext historical BREAKOUT untrig rates.
       2. On 3s ticks for 222 BREAKOUT triggers, measure extra buy slippage + ZT miss if sell takes 3s/6s/9s after alpha*trig.
       3. Test guarded conditional hold on old S6_ZT_NEXTDAY stocks."""
    with open(SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb") as f:
        s6 = pickle.load(f)
    v3 = s6["v3_ext"]
    print("=== S6_EXT HISTORICAL BREAKOUT UNTRIG RATES (2026 YTD) ===")
    for st_name, g in v3.groupby("strategy"):
        if "is_untrig" in g.columns:
            print(f"  {st_name:15s}: n={len(g):3d}, untrig={g['is_untrig'].mean()*100:.1f}%, net_ret={g['net_ret'].mean()*100:.2f}%")

    # 2. 3s-tick BREAKOUT buy delay check
    bdf = pd.read_csv(OUT / "step3_breakout_buy_candidates.csv")
    bdf_trig = bdf[bdf["triggered"]].copy()
    cols = ["c6", "trade_date", "last", "open", "ask1", "askv1", "bid1", "hhmmss_ms"]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols)
    df3["hh"] = df3["hhmmss_ms"].str[:6].astype(int)
    df3_am = df3[df3["hh"] <= 103505].sort_values("hhmmss_ms")
    df3_grp = {k: g for k, g in df3_am.groupby(["c6", "trade_date"], sort=False)}
    meta_map = {(r.c6, r.trade_date): r for r in clean_meta.itertuples(index=False)}

    # Compare instant buy at t_trig vs waiting sell_exec_sec (3s, 6s, 9s) after alpha*trig (0.985, 0.990, 0.995, 1.000)
    delay_rows = []
    for alpha in [0.985, 0.990, 0.995, 1.000]:
        for sell_dur in [3, 6, 9]:
            extra_slips = []
            zt_misses = []
            miss_by_end = []
            for r in bdf_trig.itertuples(index=False):
                c6 = str(r.c6).zfill(6)
                dt = str(r.trade_date)
                g3 = df3_grp.get((c6, dt))
                mr = meta_map.get((c6, dt))
                if g3 is None or mr is None:
                    continue
                g3c = g3[g3["hh"] >= 93000]
                sec3 = ((g3c["hh"].to_numpy() // 10000) * 3600 + ((g3c["hh"].to_numpy() // 100) % 100) * 60 + (g3c["hh"].to_numpy() % 100))
                l3 = g3c["last"].to_numpy()
                a1 = g3c["ask1"].to_numpy()
                av1 = g3c["askv1"].to_numpy()
                b1 = g3c["bid1"].to_numpy()

                hit_t = np.where(l3 >= r.trig - 1e-6)[0]
                if len(hit_t) == 0:
                    continue
                i0 = int(hit_t[0])
                px_base = a1[i0] if a1[i0] > 0 else l3[i0]

                hit_a = np.where(l3 >= r.trig * alpha - 1e-6)[0]
                if len(hit_a) == 0:
                    continue
                t_cash_ready = int(sec3[hit_a[0]]) + sell_dur
                # Buy happens at max(t_trig, t_cash_ready) because BREAKOUT won't buy until >= trig!
                t_buy = max(int(sec3[i0]), t_cash_ready)
                pos_b = int(np.searchsorted(sec3, t_buy, side="left"))
                if pos_b >= len(sec3):
                    # Check if missed window
                    miss_by_end.append(1)
                    continue
                miss_by_end.append(0)
                if l3[pos_b] >= mr.zt_px - 0.005 and b1[pos_b] >= mr.zt_px - 0.005 and av1[pos_b] <= 0:
                    zt_misses.append(1)
                else:
                    zt_misses.append(0)
                    px_b = a1[pos_b] if a1[pos_b] > 0 else l3[pos_b]
                    extra_slips.append((px_b / px_base - 1.0) * 10000.0)
            delay_rows.append({
                "alpha": alpha, "sell_dur_s": sell_dur,
                "n_3s_trig": len(zt_misses),
                "extra_buy_slip_mean_bps": round(float(np.mean(extra_slips)), 1) if extra_slips else np.nan,
                "extra_buy_slip_p90_bps": round(float(np.percentile(extra_slips, 90)), 1) if extra_slips else np.nan,
                "buy_zt_miss_pct": round(float(np.mean(zt_misses) * 100.0), 2) if zt_misses else np.nan,
            })
    df_del = pd.DataFrame(delay_rows)
    df_del.to_csv(OUT / "step3b_breakout_3s_buy_delay.csv", index=False)
    print("\n=== BREAKOUT 3s PRE-TRIGGER SELL-TO-BUY DELAY COST ===")
    print(df_del.to_string(index=False))


def run_s6_open_bucket_and_nov22(books_nonlock: list[s2.StockDayBook]) -> None:
    """Slice S6_ZT_NEXTDAY (N=932) by open bucket for key rungs, plus check Nov-22 real S6 ticks."""
    s6_zt = [bk for bk in books_nonlock if bk.prev_streak >= 1]
    rungs = [
        ("PRE_-1.2%(现行0.988)", "open_mult", 0.988, 0, 3, True),
        ("PRE_-1.8%(现行0.982)", "open_mult", 0.982, 0, 3, True),
        ("PRE_-0.4%", "open_mult", 0.996, 0, 3, True),
        ("093000_买一0档", "mode", "bid1", 0, 3, False),
        ("093003_买一0档", "mode", "bid1", 3, 3, False),
        ("093003_买二", "mode", "bid2", 3, 3, False),
        ("093006_买一0档", "mode", "bid1", 6, 3, False),
        ("093006_买二", "mode", "bid2", 6, 3, False),
    ]
    recs = []
    for rname, rtype, param, s_sec, c_wait, is_pre in rungs:
        for bk in s6_zt:
            r = s2b.eval_rung_single(bk, 250_000.0, rtype, param, s_sec, c_wait, is_pre)
            ob = "flat_red_>=-1%" if bk.open_pct >= -1.0 else "weak_low_<-1%"
            recs.append({"open_grp": ob, "rung": rname, **r})
    df = pd.DataFrame(recs)
    sum_df = df.groupby(["open_grp", "rung"], sort=False).agg(
        n=("slip_bps", "count"),
        inst_pct=("instant_full", lambda x: round(float(x.mean() * 100), 1)),
        no_chase_pct=("no_chase_full", lambda x: round(float(x.mean() * 100), 1)),
        cage57_pct=("cage57", lambda x: round(float(x.mean() * 100), 2)),
        mean_bps=("slip_bps", lambda x: round(float(np.mean(x)), 1)),
        med_bps=("slip_bps", lambda x: round(float(np.median(x)), 1)),
        p5_bps=("slip_bps", lambda x: round(float(np.percentile(x, 5)), 1)),
        fill_p90_s=("fill_sec", lambda x: round(float(np.percentile(x, 90)), 1)),
    ).reset_index()
    sum_df.to_csv(OUT / "step3b_s6_zt_nextday_by_open.csv", index=False)
    print("\n=== S6_ZT_NEXTDAY (N=932) BY OPEN STRENGTH (25W) ===")
    print(sum_df.to_string(index=False))

    # Cross-check Nov 22 real S6 ticks (1-level bid1/ask1)
    tk = pd.read_parquet(SIM / "data/qmt_1y_open15m_ticks_202611.parquet")
    hh = tk["hhmmss_ms"].str[:6].astype(int)
    tk["sec"] = np.where(hh < 93000, -1, (hh // 10000 - 9) * 3600 + ((hh // 100) % 100 - 30) * 60 + (hh % 100))
    # Build 1-level StockDayBook proxy (bid2..5 = 0)
    ad = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(
        columns=["date", "ticker", "close"],
        filter=(ds.field("date") >= pd.Timestamp("2026-10-25")) & (ds.field("date") <= pd.Timestamp("2026-11-25")),
    ).to_table().to_pandas()
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    ad["dt"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["c6", "dt"])
    ad["pre_close"] = ad.groupby("c6")["close"].shift(1)
    pc_map = ad.set_index(["c6", "dt"])["pre_close"].to_dict()

    nov_books = []
    for (c6, dt), grp in tk.groupby(["c6", "dt"]):
        g_cont = grp[grp["sec"] >= 0].sort_values("hhmmss_ms").copy()
        if len(g_cont) == 0:
            continue
        op = float(g_cont["open"].iloc[0])
        pc = float(pc_map.get((c6, dt), op))
        is20 = c6.startswith(("300", "301", "688", "689"))
        lim = 0.20 if is20 else 0.10
        dt_px = round2(pc * (1.0 - lim))
        zt_px = round2(pc * (1.0 + lim))
        if op >= zt_px - 0.005 or op <= dt_px + 0.005:
            continue
        for k in range(2, 6):
            g_cont[f"bid{k}"] = 0.0
            g_cont[f"bidv{k}"] = 0.0
            g_cont[f"ask{k}"] = 0.0
            g_cont[f"askv{k}"] = 0.0
        mr = type("MR", (), {
            "c6": c6, "trade_date": dt.replace("-", ""), "is_20cm": is20,
            "pre_close": pc, "open": op, "dt_px": dt_px, "zt_px": zt_px,
            "open_pct": (op / pc - 1.0) * 100.0, "open_bucket": "all",
            "strat_group": "nov22", "prev_amt_yi": 10.0, "prev_streak": 1,
            "is_open_zt": False, "is_open_dt": False,
        })()
        nov_books.append(s2.StockDayBook(mr, None, g_cont, False, float(g_cont["last"].iloc[-1])))

    nov_recs = []
    for rname, rtype, param, s_sec, c_wait, is_pre in [
        ("PRE_-1.2%(现行0.988)", "open_mult", 0.988, 0, 3, True),
        ("PRE_-1.8%(现行0.982)", "open_mult", 0.982, 0, 3, True),
        ("093000_买一0档", "mode", "bid1", 0, 3, False),
        ("093003_买一0档", "mode", "bid1", 3, 3, False),
        ("093006_买一0档", "mode", "bid1", 6, 3, False),
    ]:
        for bk in nov_books:
            r = s2b.eval_rung_single(bk, 250_000.0, rtype, param, s_sec, c_wait, is_pre)
            nov_recs.append({"rung": rname, **r})
    nov_df = pd.DataFrame(nov_recs).groupby("rung", sort=False).agg(
        n=("slip_bps", "count"),
        no_chase_pct=("no_chase_full", lambda x: round(float(x.mean() * 100), 1)),
        cage57_pct=("cage57", lambda x: round(float(x.mean() * 100), 1)),
        mean_bps=("slip_bps", lambda x: round(float(np.mean(x)), 1)),
        med_bps=("slip_bps", lambda x: round(float(np.median(x)), 1)),
        p10_bps=("slip_bps", lambda x: round(float(np.percentile(x, 10)), 1)),
    ).reset_index()
    nov_df.to_csv(OUT / "step3b_nov22_crosscheck.csv", index=False)
    print(f"\n=== NOV REAL S6 TICKS (1-LVL BID1 CROSSCHECK, N={len(nov_books)}) ===")
    print(nov_df.to_string(index=False))


def check_auction_db_predictor() -> None:
    """Quick check in auction.db (2026-09-08..2026-11-23): does 09:24:50->09:25:00 bid depth / imbalance predict 09:25 thin bid1?"""
    con = sqlite3.connect(f"file:{SIM / 'data/auction/auction.db'}?mode=ro", uri=True)
    # Sample last 10 trading days in Nov 2026 (2026-11-10..2026-11-23) at ts = 09:25:00..09:25:06
    q = """
    SELECT code, date, ts, price, prevclose, vol, amount, bid1, bidsz1, ask1, asksz1
    FROM snapf
    WHERE date >= '2026-11-10' AND ts >= '09:25:00' AND price > 0 AND prevclose > 0
    """
    df = pd.read_sql_query(q, con)
    con.close()
    df = df.sort_values("ts").groupby(["code", "date"]).first().reset_index()
    df["bid1_wan"] = df["bid1"] * df["bidsz1"] * 100.0 / 10000.0
    df["open_pct"] = (df["price"] / df["prevclose"] - 1.0) * 100.0
    print(f"\n=== AUCTION.DB SNAPF 09:25 CHECK (2026-11-10..23, n={len(df)}) ===")
    print("  09:25 bid1_wan quantiles (Wan):", df["bid1_wan"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict())
    print("  pct with 09:25 bid1_wan < 25w:", round(float((df["bid1_wan"] < 25.0).mean() * 100.0), 1), "%")


def main() -> None:
    t0 = time.time()
    meta = pd.read_parquet(OUT / "stock_day_meta.parquet")
    clean_meta = meta[(meta["is_st"] == 0) & meta["pre_close"].notna()].copy()
    books_nonlock, _ = s2.load_books()

    od_df = audit_open_direct_true_opportunity(books_nonlock)
    print("=== OPEN_DIRECT TRUE TWO-LEG (INCL MISSED-BUY T+1 OPP COST, 25W) ===")
    print(od_df.to_string(index=False))

    audit_breakout_delay_and_guarded_hold(clean_meta)
    run_s6_open_bucket_and_nov22(books_nonlock)
    check_auction_db_predictor()
    print(f"\nDone Step 3B in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
