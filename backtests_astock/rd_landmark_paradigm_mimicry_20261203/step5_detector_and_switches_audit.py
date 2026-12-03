#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5_detector_and_switches_audit.py
1. Run daily PIT Landmark Paradigm Detector across 2026-01-01 .. 2026-12-02.
2. Backtest Strategy A, Strategy B, and Strategy C WITH vs WITHOUT causal Eco-Break Shutdown Switches
   across full 2026 and inside each active regime window.
3. Verify Top 5 extreme trades for each strategy (raw dates, open, close, exit price/reason, net030).
4. Print live radar snapshot as of 2026-12-02 close (for 2026-12-03 trading).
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


def sim_stats(tdf, hs300, ret_col="net030_pct", exit_col="exit_date", reason_col="exit_reason"):
    if len(tdf) == 0:
        return {"n": 0}
    t = tdf[tdf[ret_col].notna()].sort_values(["entry_date", "code"]).copy()
    if len(t) == 0:
        return {"n": 0}
    rets = t[ret_col].values
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-9 else (99.0 if len(wins) > 0 else 0.0)
    ex_arr = []
    for _, r in t.iterrows():
        d0, d1 = r["signal_date"], r[exit_col]
        if d0 in hs300 and d1 in hs300:
            ex_arr.append(r[ret_col] - (hs300[d1] / hs300[d0] - 1.0) * 100.0)
    by_d = t.groupby("entry_date")[ret_col].mean().sort_index()
    eq_ew = np.cumprod(1.0 + by_d.values / 100.0)
    pk_ew = np.maximum.accumulate(np.insert(eq_ew, 0, 1.0))[1:]
    mdd_ew = float(np.max((pk_ew - eq_ew) / pk_ew) * 100.0)

    slot_trades = []
    free_date = ""
    can_same_day = True
    for _, r in t.sort_values(["entry_date", "amt_yi" if "amt_yi" in t.columns else "code"], ascending=[True, False]).iterrows():
        ed = r["entry_date"]
        if (ed > free_date) or (can_same_day and ed == free_date):
            slot_trades.append(r)
            free_date = r[exit_col]
            can_same_day = ("open" in str(r[reason_col]).lower() or "dev95" in str(r[reason_col]).lower())
    st_df = pd.DataFrame(slot_trades)
    eq_ss = np.cumprod(1.0 + st_df[ret_col].values / 100.0)
    pk_ss = np.maximum.accumulate(np.insert(eq_ss, 0, 1.0))[1:]
    mdd_ss = float(np.max((pk_ss - eq_ss) / pk_ss) * 100.0)

    d_min, d_max = t["signal_date"].min(), t[exit_col].max()
    hs_period = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0 if (d_min in hs300 and d_max in hs300) else np.nan
    return {
        "n": int(len(t)),
        "days": int(len(by_d)),
        "win_pct": round(float((rets > 0).mean() * 100.0), 1),
        "avg_030": round(float(rets.mean()), 2),
        "med_030": round(float(np.median(rets)), 2),
        "avg_060": round(float((rets - 0.30).mean()), 2),
        "pf": round(pf, 2),
        "ex300_trade": round(float(np.mean(ex_arr)), 2) if ex_arr else None,
        "ew_mult": round(float(eq_ew[-1]), 3),
        "ew_mdd": round(mdd_ew, 2),
        "ss_n": int(len(st_df)),
        "ss_win": round(float((st_df[ret_col] > 0).mean() * 100.0), 1),
        "ss_mult": round(float(eq_ss[-1]), 3),
        "ss_mdd": round(mdd_ss, 2),
        "hs300_pct": round(hs_period, 2) if not np.isnan(hs_period) else None,
        "ew_ex_hs300_pp": round((float(eq_ew[-1]) - 1.0) * 100.0 - hs_period, 1) if not np.isnan(hs_period) else None,
        "ss_ex_hs300_pp": round((float(eq_ss[-1]) - 1.0) * 100.0 - hs_period, 1) if not np.isnan(hs_period) else None,
    }


def compute_daily_landmark_radar(df, tr_a, tr_b, tr_c, st_u, name_map):
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    g = df.groupby("ticker", sort=False)
    df["zt_cnt_25d"] = g["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
    df["max_streak_25d"] = g["streak"].transform(lambda s: s.rolling(25, min_periods=1).max())
    df["max_ret20_25d"] = g["ret_20d"].transform(lambda s: s.rolling(25, min_periods=1).max())
    df["above_ma20_20d"] = (df["adj_close"] >= df["ma20"]).astype(int).groupby(df["ticker"]).transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["is_20cm"] = df["code"].str.startswith(("30", "68"))
    df["is_sz10"] = df["code"].str.startswith("00")
    df["is_sh10"] = df["code"].str.startswith("60")
    df["non_st"] = ~df["code"].isin(st_u)

    sub26 = df[(df["date_str"] >= "2026-01-01") & df["non_st"]].copy()
    dates = sorted(sub26["date_str"].unique())

    # Active Landmarks per day (PIT as of close T)
    # 1) Trend 20cm Landmark: 20cm (or float_mv >= 150yi), ret_40d >= 0.70 (or ret_60d >= 1.00), amt20_yi >= 15.0, above_ma20_20d >= 0.80
    m_l_trend = (
        ((sub26["is_20cm"]) | (sub26["float_mv_yi"] >= 150.0))
        & ((sub26["ret_40d"] >= 0.70) | (sub26["ret_60d"] >= 1.00))
        & (sub26["amt20_yi"] >= 15.0)
        & (sub26["above_ma20_20d"] >= 0.80)
        & (sub26["adj_close"] >= sub26["ma20"])
    )
    # 2) Monster Multi-Wave / Anti-Nuclear Landmark (10cm): zt_cnt_25d >= 4, amt20_yi >= 12.0, ret_40d >= 0.60, close >= ma20
    m_l_monster = (
        (~sub26["is_20cm"])
        & (sub26["zt_cnt_25d"] >= 4)
        & (sub26["amt20_yi"] >= 12.0)
        & (sub26["ret_40d"] >= 0.60)
        & (sub26["adj_close"] >= sub26["ma20"])
    )
    # 3) SZ 5-Board & SH 5-Board active counts
    m_l_sz5b = sub26["is_sz10"] & (sub26["streak"] >= 5)
    m_l_sh5b = sub26["is_sh10"] & (sub26["streak"] >= 5)
    # 4) Today 20cm big-cap >= 10% surge count (momentum breadth)
    m_20cm_surge = sub26["is_20cm"] & (sub26["float_mv_yi"] >= 60.0) & (sub26["amt_yi"] >= 15.0) & (sub26["ret_1d"] >= 0.10)

    sub26["l_trend"] = m_l_trend
    sub26["l_monster"] = m_l_monster
    sub26["l_sz5b"] = m_l_sz5b
    sub26["l_sh5b"] = m_l_sh5b
    sub26["b_20cm_surge"] = m_20cm_surge

    daily_rad = sub26.groupby("date_str").agg(
        trend_lm_cnt=("l_trend", "sum"),
        monster_lm_cnt=("l_monster", "sum"),
        sz5b_today=("l_sz5b", "sum"),
        sh5b_today=("l_sh5b", "sum"),
        surge20cm_today=("b_20cm_surge", "sum"),
        max_streak_sz=("streak", lambda s: int(s[sub26.loc[s.index, "is_sz10"]].max()) if (sub26.loc[s.index, "is_sz10"]).any() else 0),
        max_streak_sh=("streak", lambda s: int(s[sub26.loc[s.index, "is_sh10"]].max()) if (sub26.loc[s.index, "is_sh10"]).any() else 0),
    ).reset_index()

    # Rolling 10-day sums for regime state
    daily_rad["trend_lm_5d_avg"] = daily_rad["trend_lm_cnt"].rolling(5, min_periods=1).mean().round(1)
    daily_rad["monster_lm_5d_avg"] = daily_rad["monster_lm_cnt"].rolling(5, min_periods=1).mean().round(1)
    daily_rad["sz5b_15d_sum"] = daily_rad["sz5b_today"].rolling(15, min_periods=1).sum()
    daily_rad["sh5b_15d_sum"] = daily_rad["sh5b_today"].rolling(15, min_periods=1).sum()

    # Print monthly summary of Detector + Latest 10 days!
    daily_rad["ym"] = daily_rad["date_str"].str.slice(0, 7)
    print("=== 1. MONTHLY LANDMARK PARADIGM RADAR (2026-01..12) ===")
    print(daily_rad.groupby("ym").agg(
        trend_lm=("trend_lm_cnt", "mean"),
        monster_lm=("monster_lm_cnt", "mean"),
        sz5b_days=("sz5b_today", "sum"),
        sh5b_days=("sh5b_today", "sum"),
        surge20cm=("surge20cm_today", "sum"),
    ).round(2).to_string())

    print("\n=== 2. LATEST 12 TRADING DAYS RADAR (2026-11-17 .. 2026-12-02) ===")
    print(daily_rad.tail(12).to_string(index=False))

    # Print exact active Landmark names on 2026-12-02
    last_d = dates[-1]
    d_last = sub26[sub26["date_str"] == last_d]
    print(f"\n=== 3. ACTIVE LANDMARKS ON {last_d} ===")
    for lbl, col in [("Trend 20cm/BigCap Landmarks", "l_trend"), ("Monster 10cm Landmarks", "l_monster"), ("SZ >=5B", "l_sz5b"), ("SH >=5B", "l_sh5b")]:
        rows = d_last[d_last[col]].sort_values("ret_40d", ascending=False)
        items = [f"{r['code']}({name_map.get(r['code'],'')}: strk={int(r['streak'])}, r20={r['ret_20d']*100:.0f}%, r40={r['ret_40d']*100:.0f}%, amt20={r['amt20_yi']:.1f}亿)" for _, r in rows.head(10).iterrows()]
        print(f"  {lbl} ({len(rows)}): {items}")
    return daily_rad


def eval_switches(tr_a, tr_b, tr_c, daily_rad, hs300, g_map):
    rad_map = daily_rad.set_index("date_str").to_dict("index")
    all_dates = sorted(daily_rad["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    # --- Switch for Strategy B (Monster Anti-Nuclear) ---
    # Causal PIT <= signal_date (T):
    #   Condition 1 (Landmark Active): monster_lm_cnt >= 1 on signal_date (a mega-turnover 10cm monster landmark exists!)
    #   Condition 2 (No consecutive heavy drawdown): if past 3 settled Strategy B trades had >=2 losses AND mean < -2%, pause for 10 trading days (or until a paper-trade wins > +5%)
    #   Plus strictly no_zdjk & no_halt (already applied), and gap in [-6.0%, +5.5%]
    def run_b_switch(bdf):
        bdf = bdf.sort_values("entry_date").reset_index(drop=True)
        settled = []
        off_until = -1
        kept, skipped = [], []
        for _, r in bdf.iterrows():
            sd, ed = r["signal_date"], r["entry_date"]
            ed_i = date_pos.get(ed, 9999)
            rm = rad_map.get(sd, {})
            has_lm = rm.get("monster_lm_cnt", 0) >= 1
            # Paper feedback strictly settled before ed
            st_prev = [x for x in settled if x[0] < ed]
            # If last paper trade won > +5%, lift cooldown early!
            if len(st_prev) >= 1 and st_prev[-1][1] >= 5.0 and ed_i <= off_until:
                off_until = -1
            if len(st_prev) >= 3:
                l3 = st_prev[-3:]
                if sum(1 for x in l3 if x[1] <= 0) >= 2 and np.mean([x[1] for x in l3]) < -2.0:
                    off_until = max(off_until, ed_i + 10)
            is_on = has_lm and (ed_i > off_until)
            if pd.notna(r["net030_pct"]) and r["exit_date"] is not None:
                settled.append((r["exit_date"], float(r["net030_pct"])))
            if is_on:
                kept.append(r)
            else:
                skipped.append((ed, r["code"], r["name"], r["net030_pct"], has_lm, ed_i <= off_until))
        return pd.DataFrame(kept), skipped

    b_on, b_skip = run_b_switch(tr_b)
    print("\n=== 4. STRATEGY B (amt>=15yi, gap[-6,+5.5], Day4Close) NO-SWITCH vs ECO-SWITCH ===")
    print("  B_2026_Full NO-SWITCH  :", sim_stats(tr_b, hs300))
    print("  B_2026_Full WITH-SWITCH:", sim_stats(b_on, hs300))
    print("  B_Ph3(11-12) WITH-SW   :", sim_stats(b_on[b_on["entry_date"] >= "2026-11-01"], hs300))
    print("  B_Ph1+2(01-10) SKIPPED :", len([x for x in b_skip if x[0] < "2026-11-01"]), "kept:", len(b_on[b_on["entry_date"] < "2026-11-01"]))
    print("  B_Ph3 kept trades      :\n", b_on[b_on["entry_date"] >= "2026-10-25"][["code", "name", "signal_date", "entry_date", "entry_open", "entry_gap_pct", "exit_date", "exit_reason", "net030_pct"]].to_string(index=False))

    # --- Switch for Strategy C (20cm Mid/Large Trend MA20-Pullback Re-Acceleration) ---
    # Recompute exact Day4 Close exit (held 4 days: ei -> ei+3) with dt_defer for Strategy C!
    c_d4 = tr_c.copy()
    d4_rets, d4_dates, d4_reasons = [], [], []
    for _, r in c_d4.iterrows():
        gt = g_map[r["ticker"]]
        ei = gt.index[gt["date_str"] == r["entry_date"]].tolist()[0]
        e_aop = float(gt.loc[ei, "adj_open"])
        if ei + 3 < len(gt):
            r4 = gt.loc[ei + 3]
            px = float(r4["adj_close"])
            dt = r4["date_str"]
            rs = "Day4_Close"
            if bool(r4["is_dt"]):
                px, dt, rs = None, None, "pending_dt_defer"
                for k in range(ei + 4, len(gt)):
                    rk = gt.loc[k]
                    is_yz = bool(rk["is_dt"]) and float(rk["open"]) <= float(rk["dt_eff"]) + 0.005 and float(rk["high"]) <= float(rk["dt_eff"]) + 0.005
                    if not is_yz and float(rk["open"]) > 0:
                        px, dt, rs = float(rk["adj_open"]), rk["date_str"], "dt_defer_open"
                        break
            d4_rets.append(round((px / e_aop - 1.0 - 0.003) * 100.0, 2) if px is not None else np.nan)
            d4_dates.append(dt); d4_reasons.append(rs)
        else:
            d4_rets.append(np.nan); d4_dates.append(None); d4_reasons.append("Pending")
    c_d4["net030_pct"] = d4_rets
    c_d4["exit_date"] = d4_dates
    c_d4["exit_reason"] = d4_reasons
    c_d4.to_csv(f"{OUT}/strategy_c_d4_trades_2026.csv", index=False)

    # Causal PIT Switch for Strategy C:
    #   1) Landmark Active: trend_lm_5d_avg >= 2.0 (at least 2 active 20cm/big-cap trend landmarks!)
    #   2) Imitator Payoff Healthy (rolling last 8 settled trades of Strategy C strictly < entry_date):
    #      Wait: on cold start or after cooldown, allow a "probe" when trend_lm_cnt increases OR past-10d paper trades mean > +2%!
    #      Specifically: track rolling settled trades. If len >= 6 and last 6 settled mean < -1.0% (or win_rate < 40%), flip C_ECO_OFF!
    #      While C_ECO_OFF, paper-track signals: flip C_ECO_ON as soon as last 3 settled paper trades have >=2 wins AND mean > +3.0% (AND trend_lm_5d_avg >= 2.0)!
    def run_c_switch(cdf):
        cdf = cdf.sort_values(["entry_date", "amt_yi"], ascending=[True, False]).reset_index(drop=True)
        settled = []  # (exit_date, net030)
        c_state_on = False
        kept, skipped = [], []
        # Pre-check per date so all trades on same day get same switch decision!
        dates_c = sorted(cdf["entry_date"].unique())
        day_state = {}
        for ed in dates_c:
            # Find previous trading day sd
            ed_i = date_pos[ed]
            sd = all_dates[ed_i - 1] if ed_i > 0 else ed
            rm = rad_map.get(sd, {})
            lm_ok = rm.get("trend_lm_5d_avg", 0) >= 2.0
            st_prev = [x[1] for x in settled if x[0] < ed]
            if not lm_ok:
                c_state_on = False
            else:
                if c_state_on:
                    # Check shutdown: last 6 settled trades mean < -1.5% OR last 4 all losses
                    if len(st_prev) >= 6 and np.mean(st_prev[-6:]) < -1.5:
                        c_state_on = False
                    elif len(st_prev) >= 4 and all(v <= 0 for v in st_prev[-4:]):
                        c_state_on = False
                else:
                    # Check activation/recovery:
                    # Either last 4 settled trades have >= 3 wins and mean > +2.0%
                    # OR last 2 settled trades both > +5% (strong fresh breakout!)
                    if len(st_prev) >= 4 and sum(1 for v in st_prev[-4:] if v > 0) >= 3 and np.mean(st_prev[-4:]) > 2.0:
                        c_state_on = True
                    elif len(st_prev) >= 2 and st_prev[-1] > 5.0 and st_prev[-2] > 5.0:
                        c_state_on = True
                    elif len(st_prev) == 0 and lm_ok:
                        c_state_on = True
            day_state[ed] = (c_state_on, lm_ok, len(st_prev))
            # Add today's trades to paper settled log
            for _, rr in cdf[cdf["entry_date"] == ed].iterrows():
                if pd.notna(rr["net030_pct"]) and rr["exit_date"] is not None:
                    settled.append((rr["exit_date"], float(rr["net030_pct"])))

        for _, r in cdf.iterrows():
            st_on, lm_ok, _ = day_state[r["entry_date"]]
            if st_on:
                kept.append(r)
            else:
                skipped.append((r["entry_date"], r["code"], r["name"], r["net030_pct"], lm_ok))
        return pd.DataFrame(kept), skipped, day_state

    c_on, c_skip, c_dstate = run_c_switch(c_d4)
    print("\n=== 5. STRATEGY C (20cm Trend MA20-Pullback, Day4Close) NO-SWITCH vs ECO-SWITCH ===")
    print("  C_2026_Full NO-SWITCH  :", sim_stats(c_d4, hs300))
    print("  C_2026_Full WITH-SWITCH:", sim_stats(c_on, hs300))
    print("  C_Ph1(04-06) NO-SWITCH :", sim_stats(c_d4[(c_d4["entry_date"] >= "2026-04-01") & (c_d4["entry_date"] <= "2026-06-30")], hs300))
    print("  C_Ph1(04-06) WITH-SW   :", sim_stats(c_on[(c_on["entry_date"] >= "2026-04-01") & (c_on["entry_date"] <= "2026-06-30")], hs300))
    print("  C_Ph2(07-10) NO-SWITCH :", sim_stats(c_d4[(c_d4["entry_date"] >= "2026-07-01") & (c_d4["entry_date"] <= "2026-10-31")], hs300))
    print("  C_Ph2(07-10) WITH-SW   :", sim_stats(c_on[(c_on["entry_date"] >= "2026-07-01") & (c_on["entry_date"] <= "2026-10-31")], hs300))
    print("  C_Ph3(11-12) NO-SWITCH :", sim_stats(c_d4[c_d4["entry_date"] >= "2026-11-01"], hs300))
    print("  C_Ph3(11-12) WITH-SW   :", sim_stats(c_on[c_on["entry_date"] >= "2026-11-01"], hs300))

    # Print Strategy C switch state transitions in 2026
    prev_st = None
    print("\n=== 6. STRATEGY C SWITCH STATE TRANSITIONS ===")
    for ed in sorted(c_dstate.keys()):
        st_on, lm_ok, n_st = c_dstate[ed]
        if st_on != prev_st:
            print(f"  {ed}: state={'ON' if st_on else 'OFF'} (lm_ok={lm_ok}, paper_settled={n_st})")
            prev_st = st_on

    # === 7. TOP 5 EXTREME TRADES VERIFICATION (Q8) ===
    print("\n=== 7. TOP 5 EXTREME TRADES AUDIT (STRATEGY A SZ, STRATEGY B ON, STRATEGY C ON) ===")
    tr_a = pd.read_csv(f"{OUT}/strategy_a_5b_trades_2026.csv", dtype={"code": str})
    a_sz = tr_a[(tr_a["entry_date"] >= "2026-07-01") & (tr_a["mkt"] == "SZ") & tr_a["net030_pct"].notna()]
    print("-- Strategy A (SZ 2026-07..12) Top 3 Best & Top 2 Worst --")
    print(pd.concat([a_sz.sort_values("net030_pct", ascending=False).head(3), a_sz.sort_values("net030_pct").head(2)])[["code","name","five_date","entry_date","entry_open","exit_date","exit_reason","net030_pct"]].to_string(index=False))

    print("\n-- Strategy B (WITH-SWITCH 2026) Top 5 Extreme --")
    print(pd.concat([b_on.sort_values("net030_pct", ascending=False).head(3), b_on.sort_values("net030_pct").head(2)])[["code","name","signal_date","entry_date","entry_open","exit_date","exit_reason","net030_pct"]].to_string(index=False))

    print("\n-- Strategy C (WITH-SWITCH 2026) Top 5 Best & Top 5 Worst --")
    c_comp = c_on[c_on["net030_pct"].notna()]
    print(pd.concat([c_comp.sort_values("net030_pct", ascending=False).head(5), c_comp.sort_values("net030_pct").head(5)])[["code","name","signal_date","entry_date","entry_open","exit_date","exit_reason","net030_pct"]].to_string(index=False))


def main():
    idx_maps = load_indices()
    hs300 = idx_maps["sh000300"]
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    name_map = {}
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()
    conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_z.execute("SELECT sec_code, sec_name FROM zt_micro_tape WHERE trade_date >= '2025-10-01' GROUP BY sec_code HAVING MAX(trade_date)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_z.close()

    # Add is_dt check helper col dt_eff for sell_dt_defer
    df["dt_eff"] = df["dt_price_eff"]
    g_map = {tk: g.sort_values("date_str").reset_index(drop=True) for tk, g in df.groupby("ticker")}

    tr_a = pd.read_csv(f"{OUT}/strategy_a_5b_trades_2026.csv", dtype={"code": str})
    tr_b = pd.read_csv(f"{OUT}/strategy_b15_trades_2026.csv", dtype={"code": str})
    tr_c = pd.read_csv(f"{OUT}/strategy_c_trades_2026.csv", dtype={"code": str})
    tr_b["code"] = tr_b["code"].str.zfill(6)
    tr_c["code"] = tr_c["code"].str.zfill(6)

    daily_rad = compute_daily_landmark_radar(df, tr_a, tr_b, tr_c, st_u, name_map)
    daily_rad.to_csv(f"{OUT}/daily_landmark_radar_2026.csv", index=False)
    eval_switches(tr_a, tr_b, tr_c, daily_rad, hs300, g_map)


if __name__ == "__main__":
    main()
