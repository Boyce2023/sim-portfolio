#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3a_reconcile_5b_and_explore_mimics.py
1. Reconcile exact DEV95 + dt_defer (limit-down / unbuyable deferral) logic against merged_final.csv.
2. Explore full-year 2026 monthly performance of:
   - Strategy A: 5-board SH vs SZ & regulatory-filtered variants
   - Strategy B family: Landmark Rebound / Second-Wave Monster Mimicry (哈药/金健/九阳 paradigm)
   - Strategy C family: Trend / 20cm High-Liquidity Momentum Mimicry (中际旭创 / 华丰 / 华胜天成 paradigm)
Strictly PIT, zero yfinance, zero lookahead.
"""
import json
import math
import os
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
DOC5 = "/Users/huaichuaibeimeng/claude-projects/docs/90_内部_给Claude读/astock/五板策略明细/merged_final.csv"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"


def load_indices():
    idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
    out = {}
    for k in ["sh000002", "sz399107", "sh000300"]:
        mp = {}
        if isinstance(idx_d.get(k), dict):
            mp = {dt: float(v) for dt, v in idx_d[k].items()}
        elif isinstance(idx_d.get(k), list):
            for row in idx_d[k]:
                if isinstance(row, (list, tuple)):
                    mp[str(row[0])[:10]] = float(row[2]) if len(row) > 2 else float(row[1])
                elif isinstance(row, dict):
                    mp[str(row.get("date"))[:10]] = float(row.get("close"))
        out[k] = mp
    return out


def sell_with_dt_defer(g, idx_start, exit_price_adj, exit_date, reason):
    """If target exit day closes at limit-down (or one-price limit-down), defer to first subsequent non-limit-down open (or close if unblocked intraday? Wait: merged_final uses delayed_first_sellable_open!)."""
    n = len(g)
    r = g.loc[idx_start]
    # Check if day idx_start is limit-down at close (or cannot sell at close)
    if bool(r["is_dt"]):
        # Defer to first k > idx_start where open is NOT one-price limit-down (open > dt_price_eff + 0.005)
        for k in range(idx_start + 1, n):
            rk = g.loc[k]
            is_yizi_dt = bool(rk["is_dt"]) and (float(rk["open"]) <= float(rk["dt_price_eff"]) + 0.005) and (float(rk["high"]) <= float(rk["dt_price_eff"]) + 0.005)
            if not is_yizi_dt and float(rk["open"]) > 0:
                return float(rk["adj_open"]), rk["date_str"], "delayed_first_sellable_open"
        return None, None, "pending_dt_defer"
    return exit_price_adj, exit_date, reason


def calc_95_line(bars_up_to_frozen, idx_map, frozen_date):
    idx_prev = idx_map.get(frozen_date)
    if not idx_prev or len(bars_up_to_frozen) < 1:
        return None
    cands = []
    for b in bars_up_to_frozen[-10:]:
        bd, bc = b["date_str"], float(b["close"])
        ib = idx_map.get(bd)
        if not ib:
            continue
        p95 = bc * (0.95 + idx_prev / ib)
        cands.append(p95)
    if not cands:
        return None
    return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0


def test_5b_reconcile(df, idx_maps):
    m5 = pd.read_csv(DOC5)
    m5["code6"] = m5["code"].astype(str).str.zfill(6)
    g_map = {tk: g.sort_values("date_str").reset_index(drop=True) for tk, g in df.groupby("ticker")}

    diffs = []
    for _, row in m5[m5["entry_date"].notna()].iterrows():
        c6 = row["code6"]
        tk = f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"
        g = g_map[tk]
        ed = row["entry_date"]
        idxs = g.index[g["date_str"] == ed].tolist()
        if not idxs:
            continue
        ei = idxs[0]
        e_adj_open = float(g.loc[ei, "adj_open"])
        mkt = "SH" if c6.startswith("6") else "SZ"
        idx_m = idx_maps["sh000002"] if mkt == "SH" else idx_maps["sz399107"]

        # Note: DEV95 checks day 2..4 (ei+1..ei+3). Note if high >= p95 AND not limit-up-blocked-sell (obviously hitting p95 can always sell unless one-price limit-down, which doesn't hit p95).
        # Wait: what if on day4 close it's limit-down? Then dt_defer!
        # Wait: why did 003032 & 600721 differ? Let's print p95 for days ei+1..ei+3!
        p95s = []
        hit = None
        for k in range(ei + 1, min(len(g), ei + 4)):
            frz_d = g.loc[k - 1, "date_str"]
            p95 = calc_95_line(g.iloc[max(0, k - 15):k].to_dict("records"), idx_m, frz_d)
            rk = g.loc[k]
            p95s.append((rk["date_str"], p95, float(rk["open"]), float(rk["high"]), float(rk["close"]), bool(rk["is_dt"])))
            if hit is None and p95 is not None and float(rk["high"]) >= p95 - 1e-6:
                fill_raw = max(float(rk["open"]), p95)
                fill_adj = fill_raw / float(rk["qfq_factor"] or 1.0)
                hit = (fill_adj, rk["date_str"], f"day{k-ei+1}_dev95")
        if hit is None and ei + 3 < len(g):
            r4 = g.loc[ei + 3]
            px, dt, rs = sell_with_dt_defer(g, ei + 3, float(r4["adj_close"]), r4["date_str"], "scheduled_close")
            if px is not None:
                hit = (px, dt, rs)
        if hit:
            net030 = round((hit[0] / e_adj_open - 1.0 - 0.003) * 100.0, 2)
            m5_val = row["DEV95_day2to4_net030_pct"]
            if pd.notna(m5_val) and abs(net030 - m5_val) > 0.5:
                diffs.append((c6, row["name_current"], ed, m5_val, net030, hit[2], row["DEV95_day2to4_reason"], p95s))
    print("=== 5B RECONCILE REMAINING DIFFS (>0.5%) ===")
    for d in diffs:
        print(d[:7])
        for p in d[7]:
            print("   ", p)


def explore_strategy_b_and_c(df, idx_maps, name_map, st_u):
    """
    Vectorized feature prep + exact next-day open entry -> mechanical exit backtest across ALL 2026 (2026-01-01..2026-12-02)
    so we can see monthly performance of each clean PIT mimicry paradigm!
    """
    hs300 = idx_maps["sh000300"]
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    # Precompute clean PIT features per ticker
    # Note: signals computed on day T (using <= T data), entry on day T+1 open (excluding yizi/suspended),
    # OR for intraday / T+1 open checks, strictly only T-1 and T open!
    g = df.groupby("ticker", sort=False)
    df["zt_cnt_15d"] = g["is_zt"].transform(lambda s: s.rolling(15, min_periods=1).sum())
    df["zt_cnt_25d"] = g["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
    df["max_streak_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["max_streak_30d"] = g["streak"].transform(lambda s: s.rolling(30, min_periods=1).max())
    df["max_ret20_30d"] = g["ret_20d"].transform(lambda s: s.rolling(30, min_periods=1).max())
    df["high_20d"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max())
    df["high_60d"] = g["adj_high"].transform(lambda s: s.rolling(60, min_periods=20).max())
    df["prev_high_20d"] = g["high_20d"].shift(1)
    df["prev_high_60d"] = g["high_60d"].shift(1)
    df["above_ma10_cnt15"] = (df["adj_close"] >= df["ma10"]).astype(int)
    df["above_ma10_15d"] = g["above_ma10_cnt15"].transform(lambda s: s.rolling(15, min_periods=10).mean())
    df["above_ma20_cnt20"] = (df["adj_close"] >= df["ma20"]).astype(int)
    df["above_ma20_20d"] = g["above_ma20_cnt20"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False)
    df["amt_ratio20"] = df["amt_yi"] / df["amt20_yi"].replace(0, np.nan)
    df["is_zhenyang"] = df["adj_close"] > df["adj_open"]

    # Next-day entry info (T+1)
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_adj_open"] = g["adj_open"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False)
    df["next_open_raw"] = g["open"].shift(-1)
    df["next_close_adj"] = g["adj_close"].shift(-1)

    # Multi-horizon raw open-to-close / open-to-T+k returns (with simple MA5/MA10 or fixed T+3/T+5 exits first for fast monthly scan!)
    # Exact portfolio simulation with dt_defer & intraday trailing comes in step3b for selected strategies!
    # Here compute T+1 open -> T+2 close (H2), T+3 close (H3), T+4 close (H4), T+5 close (H5)
    for k in [2, 3, 4, 5]:
        df[f"fut_c{k}"] = g["adj_close"].shift(-k)
        df[f"fut_d{k}"] = g["date_str"].shift(-k)
        df[f"ret_h{k}_net030"] = (df[f"fut_c{k}"] / df["next_adj_open"] - 1.0 - 0.003) * 100.0

    # Filter 2026 & non-ST & next day tradable (next_open_raw > 0 and not yizi)
    m = (
        (df["date_str"] >= "2026-01-01")
        & (df["date_str"] <= "2026-11-26")
        & (~df["code"].isin(st_u))
        & (df["next_open_raw"] > 0)
        & (~df["next_is_yizi"])
    )
    cand = df[m].copy()
    cand["is_20cm"] = cand["code"].str.startswith(("30", "68"))
    cand["is_10cm"] = ~cand["is_20cm"]
    cand["ym"] = cand["next_date"].str.slice(0, 7)

    # Helper to summarize by phase (Jan-Mar, Apr-Jun, Jul-Sep, Oct, Nov)
    def eval_rule(label, mask, hcol="ret_h4_net030"):
        s = cand[mask & cand[hcol].notna()].copy()
        if len(s) == 0:
            print(f"  {label}: 0 trades")
            return
        # Deduplicate or show both all signals and max 1/day or 1/stock-cooldown
        # Apply 5-day per-stock cooldown to avoid overlapping daily triggers on same run
        s = s.sort_values(["ticker", "next_date"])
        kept = []
        last_d = {}
        for _, r in s.iterrows():
            tk = r["ticker"]
            nd = r["next_date"]
            if tk in last_d and (date_pos[nd] - date_pos[last_d[tk]]) < 5:
                continue
            last_d[tk] = nd
            kept.append(r)
        s = pd.DataFrame(kept)
        print(f"\n--- {label} (cooldown=5d, total_n={len(s)}, exit={hcol}) ---")
        for ph, d0, d1 in [
            ("26Q1 (01-03)", "2026-01-01", "2026-03-31"),
            ("Phase1 (04-06)", "2026-04-01", "2026-06-30"),
            ("Phase2 (07-09)", "2026-07-01", "2026-09-30"),
            ("Phase2b (10)",   "2026-10-01", "2026-10-31"),
            ("Phase3 (11-12)", "2026-11-01", "2026-12-02"),
        ]:
            sp = s[(s["next_date"] >= d0) & (s["next_date"] <= d1)]
            if len(sp) == 0:
                print(f"  {ph:14s}: n=  0")
                continue
            wr = (sp[hcol] > 0).mean() * 100
            avg = sp[hcol].mean()
            med = sp[hcol].median()
            # HS300 over same days
            ex_list = []
            dcol = f"fut_d{hcol.split('_h')[1][0]}"
            for _, rr in sp.iterrows():
                if rr["date_str"] in hs300 and rr[dcol] in hs300:
                    ex_list.append(rr[hcol] - (hs300[rr[dcol]] / hs300[rr["date_str"]] - 1.0) * 100.0)
            ex = np.mean(ex_list) if ex_list else np.nan
            # Daily equal-weight average
            by_d = sp.groupby("next_date")[hcol].mean()
            mult_d = float(np.prod(1.0 + by_d / 100.0))
            print(f"  {ph:14s}: n={len(sp):3d} ({len(by_d):2d}d), win={wr:5.1f}%, avg={avg:+6.2f}%, med={med:+6.2f}%, ex300={ex:+6.2f}%, dayEW_mult={mult_d:.3f}x")

    print("\n=== EXPLORING PARADIGM B (哈药/金健/九阳 断板反包二波妖股) & PARADIGM C (中际/华丰 趋势加速) ===")

    # B1: High-visibility 10cm former >=3-board (or >=4-board) stock breaks ZT, pulls back / consolidates above MA10 or MA20, then RE-IGNITES with ZT (反包首板)! Buy T+1 open <= +5.5%
    eval_rule(
        "B1_Former3B_ReIgnite_ZT (10cm, max_strk_20d>=3, prev_not_zt, today_is_zt, amt>=8yi, close>=ma20, next_open<=5.5%)",
        cand["is_10cm"] & (cand["max_streak_20d"] >= 3) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["amt_yi"] >= 8.0) & (cand["adj_close"] >= cand["ma20"]) & (cand["next_open_pct"] <= 0.055),
        "ret_h3_net030"
    )
    eval_rule(
        "B1b_Former4B_ReIgnite_ZT (10cm, max_strk_30d>=4, prev_not_zt, today_is_zt, amt>=8yi, close>=ma20, next_open<=5.5%)",
        cand["is_10cm"] & (cand["max_streak_30d"] >= 4) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["amt_yi"] >= 8.0) & (cand["adj_close"] >= cand["ma20"]) & (cand["next_open_pct"] <= 0.055),
        "ret_h3_net030"
    )
    eval_rule(
        "B1c_JiuYang_Style_Monster_ReIgnite (10cm, zt_cnt_25d>=3, amt20>=10yi, above_ma20_20d>=0.85, prev_not_zt, today_is_zt, next_open<=5.5%)",
        cand["is_10cm"] & (cand["zt_cnt_25d"] >= 3) & (cand["amt20_yi"] >= 10.0) & (cand["above_ma20_20d"] >= 0.85) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["next_open_pct"] <= 0.055),
        "ret_h3_net030"
    )
    eval_rule(
        "B2_JiuYang_Style_BigDip_Buy (10cm, max_strk_30d>=4 or zt_cnt_25d>=4, amt20>=12yi, close>=ma10, today_ret<=-4% & above MA10, next_open in [-5%,+3%])",
        cand["is_10cm"] & ((cand["max_streak_30d"] >= 4) | (cand["zt_cnt_25d"] >= 4)) & (cand["amt20_yi"] >= 12.0) & (cand["adj_close"] >= cand["ma10"] * 0.98) & (cand["ret_1d"] <= -0.04) & (cand["next_open_pct"].between(-0.05, 0.03)),
        "ret_h3_net030"
    )
    eval_rule(
        "B3_ReIgnite_2ndBoard (10cm, zt_cnt_25d>=4, streak==2, amt>=10yi, close>=ma20, next_open in [-3%,+6%])",
        cand["is_10cm"] & (cand["zt_cnt_25d"] >= 4) & (cand["streak"] == 2) & (cand["amt_yi"] >= 10.0) & (cand["adj_close"] >= cand["ma20"]) & (cand["next_open_pct"].between(-0.03, 0.06)),
        "ret_h3_net030"
    )
    eval_rule(
        "B4_Broken3to4B_FirstRedYin_LowOpen (10cm, prev_streak>=3, today_not_zt & close>open & close>ma10, amt>=10yi, next_open in [-5%,+3%])",
        cand["is_10cm"] & (cand["prev_streak"] >= 3) & (~cand["is_zt"]) & (cand["is_zhenyang"]) & (cand["amt_yi"] >= 10.0) & (cand["next_open_pct"].between(-0.05, 0.03)),
        "ret_h3_net030"
    )

    # C1: 20cm / Mega-Trend Acceleration (中际旭创 / 华丰科技 / 华胜天成 paradigm)
    eval_rule(
        "C1_20cm_Trend_Breakout (20cm, amt20>=8yi, float_mv>=40yi, ma5>ma10>ma20, above_ma20_20d>=0.85, close>=prev_high_20d, ret_1d>=8%, next_open<=6%)",
        cand["is_20cm"] & (cand["amt20_yi"] >= 8.0) & (cand["float_mv_yi"] >= 40.0) & (cand["ma5"] > cand["ma10"]) & (cand["ma10"] > cand["ma20"]) & (cand["above_ma20_20d"] >= 0.85) & (cand["adj_close"] >= cand["prev_high_20d"]) & (cand["ret_1d"] >= 0.08) & (cand["next_open_pct"] <= 0.06),
        "ret_h5_net030"
    )
    eval_rule(
        "C2_20cm_Trend_Pullback_MA5_10 (20cm, amt20>=10yi, float_mv>=50yi, ret_20d>=0.35, ma10>ma20, above_ma20_20d>=0.9, low<=ma10*1.01 & close>=ma10, ret_1d>=0.02, next_open<=0.03)",
        cand["is_20cm"] & (cand["amt20_yi"] >= 10.0) & (cand["float_mv_yi"] >= 50.0) & (cand["ret_20d"] >= 0.35) & (cand["ma10"] > cand["ma20"]) & (cand["above_ma20_20d"] >= 0.90) & (cand["adj_low"] <= cand["ma10"] * 1.01) & (cand["adj_close"] >= cand["ma10"]) & (cand["ret_1d"] >= 0.02) & (cand["next_open_pct"] <= 0.03),
        "ret_h5_net030"
    )
    eval_rule(
        "C3_AllA_BigTrend_Leader_Ignite (amt20>=15yi, float_mv>=80yi, ret_20d in [0.25,0.80], ma5>ma10>ma20, above_ma20_20d>=0.85, ret_1d>=0.07, amt_ratio20>=1.5, next_open<=0.04)",
        (cand["amt20_yi"] >= 15.0) & (cand["float_mv_yi"] >= 80.0) & (cand["ret_20d"].between(0.25, 0.80)) & (cand["ma5"] > cand["ma10"]) & (cand["ma10"] > cand["ma20"]) & (cand["above_ma20_20d"] >= 0.85) & (cand["ret_1d"] >= 0.07) & (cand["amt_ratio20"] >= 1.5) & (cand["next_open_pct"] <= 0.04),
        "ret_h5_net030"
    )
    eval_rule(
        "C4_20cm_ZT_HighTrend (20cm, is_zt, amt>=8yi, ret_20d>=0.20, close>=prev_high_60d, next_open in [-4%, +6%])",
        cand["is_20cm"] & (cand["is_zt"]) & (cand["amt_yi"] >= 8.0) & (cand["ret_20d"] >= 0.20) & (cand["adj_close"] >= cand["prev_high_60d"]) & (cand["next_open_pct"].between(-0.04, 0.06)),
        "ret_h4_net030"
    )


if __name__ == "__main__":
    idx_maps = load_indices()
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    name_map = {}
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()

    test_5b_reconcile(df, idx_maps)
    explore_strategy_b_and_c(df, idx_maps, name_map, st_u)
