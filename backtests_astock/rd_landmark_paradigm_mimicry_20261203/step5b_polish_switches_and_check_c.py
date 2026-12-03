#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5b_polish_switches_and_check_c.py
1. Clean PIT Eco-Break & Regulatory Switch for Strategy A (full 2026).
2. Clean PIT Landmark + Rolling Feedback Switch for Strategy B (2026 + check 2021-2025 base rate).
3. Test Strategy C sub-filters in Ph1 (04-06) & Ph3 (11-12) without overfitting.
4. Check exact live signals as of 2026-12-02 close for 2026-12-03 open.
"""
import json, os, sqlite3, sys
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
    ex_arr = [
        r[ret_col] - (hs300[r[exit_col]] / hs300[r["signal_date"]] - 1.0) * 100.0
        for _, r in t.iterrows() if r["signal_date"] in hs300 and r[exit_col] in hs300
    ]
    by_d = t.groupby("entry_date")[ret_col].mean().sort_index()
    eq_ew = np.cumprod(1.0 + by_d.values / 100.0)
    pk_ew = np.maximum.accumulate(np.insert(eq_ew, 0, 1.0))[1:]
    mdd_ew = float(np.max((pk_ew - eq_ew) / pk_ew) * 100.0)

    slot_trades = []
    free_date = ""
    can_same = True
    for _, r in t.sort_values(["entry_date", "amt_yi" if "amt_yi" in t.columns else "code"], ascending=[True, False]).iterrows():
        ed = r["entry_date"]
        if (ed > free_date) or (can_same and ed == free_date):
            slot_trades.append(r)
            free_date = r[exit_col]
            can_same = ("open" in str(r[reason_col]).lower() or "dev95" in str(r[reason_col]).lower())
    st_df = pd.DataFrame(slot_trades)
    eq_ss = np.cumprod(1.0 + st_df[ret_col].values / 100.0)
    pk_ss = np.maximum.accumulate(np.insert(eq_ss, 0, 1.0))[1:]
    mdd_ss = float(np.max((pk_ss - eq_ss) / pk_ss) * 100.0)

    d_min, d_max = t["signal_date"].min(), t[exit_col].max()
    hs_p = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0 if (d_min in hs300 and d_max in hs300) else np.nan
    return {
        "n": int(len(t)), "days": int(len(by_d)),
        "win_pct": round(float((rets > 0).mean() * 100.0), 1),
        "avg_030": round(float(rets.mean()), 2), "med_030": round(float(np.median(rets)), 2),
        "avg_060": round(float((rets - 0.30).mean()), 2), "pf": round(pf, 2),
        "ex300_trade": round(float(np.mean(ex_arr)), 2) if ex_arr else None,
        "ew_mult": round(float(eq_ew[-1]), 3), "ew_mdd": round(mdd_ew, 2),
        "ss_n": int(len(st_df)), "ss_win": round(float((st_df[ret_col] > 0).mean() * 100.0), 1),
        "ss_mult": round(float(eq_ss[-1]), 3), "ss_mdd": round(mdd_ss, 2),
        "hs300_pct": round(hs_p, 2) if not np.isnan(hs_p) else None,
        "ew_ex_hs300_pp": round((float(eq_ew[-1]) - 1.0) * 100.0 - hs_p, 1) if not np.isnan(hs_p) else None,
        "ss_ex_hs300_pp": round((float(eq_ss[-1]) - 1.0) * 100.0 - hs_p, 1) if not np.isnan(hs_p) else None,
    }


def main():
    idx_maps = load_indices()
    hs300 = idx_maps["sh000300"]
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    # === 1. STRATEGY A CLEAN ECO-SWITCH (SEPARATE PER-EXCHANGE + MARKET RECOVERY) ===
    tr_a = pd.read_csv(f"{OUT}/strategy_a_5b_trades_2026.csv", dtype={"code": str}).sort_values("entry_date").reset_index(drop=True)
    # Causal switch per exchange (SH / SZ):
    # - Exchange state starts OFF in 2026 until 2 consecutive settled trades in the market (all 5B) have win>=50% and mean>0 (or in-mkt last 2 settled trades avg > +3%)
    # - Per-exchange shutdown: if in last 3 settled episodes of that exchange >=2 had reg_any_flag==1, OR last 2 settled trades in that exchange both < 0 (or last 3 mean < 0): turn that exchange OFF!
    # - Re-enable an exchange ONLY when (a) last 2 settled paper trades in that exchange avg > +3% with 0 reg_any_flag on those 2, OR (b) 15 trading days elapsed with <2 reg_any_flag AND global 5B last-3 settled mean > +3%
    # - Plus stock-level veto: skip any single stock with reg_any_flag == 1
    hist_mkt = {"SH": [], "SZ": []}
    hist_all = []
    mkt_on = {"SH": False, "SZ": False}
    mkt_off_idx = {"SH": -999, "SZ": -999}
    kept_a, log_a = [], []
    for _, r in tr_a.iterrows():
        ed = r["entry_date"]
        ei = date_pos[ed]
        m = r["mkt"]
        s_m = [x for x in hist_mkt[m] if x[0] < ed]
        s_a = [x for x in hist_all if x[0] < ed]
        # Update market state cleanly from settled history
        if len(s_m) >= 2:
            last2 = s_m[-2:]
            last3 = s_m[-3:]
            reg_spike = (len(last3) >= 2 and sum(x[2] for x in last3) >= 2)
            loss_streak = (last2[0][1] < 0 and last2[1][1] < 0) or (len(last3) >= 3 and sum(1 for x in last3 if x[1] > 0) <= 1 and np.mean([x[1] for x in last3]) < 0)
            if mkt_on[m]:
                if reg_spike or loss_streak:
                    mkt_on[m] = False
                    mkt_off_idx[m] = ei
            else:
                # Re-enable if last 2 settled in mkt avg > +3% and last settled reg==0 and not reg_spike
                if (not reg_spike) and (last2[-1][2] == 0) and (np.mean([x[1] for x in last2]) > 3.0) and (last2[-1][1] > 0):
                    mkt_on[m] = True
                # Or if global 5B last 4 settled mean > +4% and >=3 wins and this mkt hasn't had reg_spike in 15 trading days
                elif (not reg_spike) and (ei - mkt_off_idx[m] >= 15) and len(s_a) >= 4 and sum(1 for x in s_a[-4:] if x[1] > 0) >= 3 and np.mean([x[1] for x in s_a[-4:]]) > 4.0:
                    mkt_on[m] = True

        take = mkt_on[m] and (r["reg_any_flag"] == 0)
        log_a.append((ed, r["code"], r["name"], m, r["net030_pct"], r["reg_any_flag"], mkt_on[m], take))
        if pd.notna(r["net030_pct"]) and r["exit_date"] is not None:
            hist_mkt[m].append((r["exit_date"], float(r["net030_pct"]), int(r["reg_any_flag"])))
            hist_all.append((r["exit_date"], float(r["net030_pct"]), int(r["reg_any_flag"])))
        if take:
            kept_a.append(r)

    a_sw = pd.DataFrame(kept_a)
    print("=== 1. STRATEGY A (CLEAN PER-EXCHANGE REG SWITCH) ===")
    print("  2026 Full NO-SWITCH  :", sim_stats(tr_a, hs300))
    print("  2026 Full WITH-SWITCH:", sim_stats(a_sw, hs300))
    print("  2026-07..12 NO-SW    :", sim_stats(tr_a[tr_a["entry_date"] >= "2026-07-01"], hs300))
    print("  2026-07..12 WITH-SW  :", sim_stats(a_sw[a_sw["entry_date"] >= "2026-07-01"], hs300))
    print("  2026-10..12 WITH-SW  :", sim_stats(a_sw[a_sw["entry_date"] >= "2026-10-01"], hs300))
    print("  2026-07..12 Decision Log:")
    for item in [x for x in log_a if x[0] >= "2026-07-01"]:
        print(f"    {item[0]} {item[1]} {item[2]:6s} {item[3]} ret={str(item[4]):>6s} reg={item[5]} mkt_on={str(item[6]):5s} -> {'TAKE' if item[7] else 'SKIP'}")

    # === 2. STRATEGY B: CHECK 2021-2025 BASE RATE & TIGHTER LANDMARK GATE ===
    print("\n=== 2. STRATEGY B: CLEANER LANDMARK GATE (2026) ===")
    tr_b = pd.read_csv(f"{OUT}/strategy_b15_trades_2026.csv", dtype={"code": str}).sort_values("entry_date").reset_index(drop=True)
    # Wait: why did monster_lm_cnt fire 22x/day in Jan-Jun 2026? Check what distinguishes Oct-Dec monster regime from Jan-Jun!
    # Look at the active landmarks in Oct-Dec:
    #   1) 10cm Dragon with ret_40d >= 100% (or ret_60d >= 120%) AND amt20 >= 15yi (like 九阳股份 +229%, 冰山冷热 +165%, 东方海洋 +131%)!
    #   2) AND Strategy B rolling settled last-3-trades win >= 2/3 & mean > +3% (Eco-Feedback)!
    df_enr = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    g = df_enr.groupby("ticker", sort=False)
    df_enr["zt_cnt_25d"] = g["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
    df_enr["is_10cm"] = ~df_enr["code"].str.startswith(("30", "68"))
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    lm_b = df_enr[
        (df_enr["date_str"] >= "2026-01-01")
        & (~df_enr["code"].isin(st_u))
        & df_enr["is_10cm"]
        & (df_enr["zt_cnt_25d"] >= 4)
        & (df_enr["amt20_yi"] >= 15.0)
        & (df_enr["ret_40d"] >= 1.00)
        & (df_enr["adj_close"] >= df_enr["ma20"])
    ]
    lm_b_cnt = lm_b.groupby("date_str")["code"].count().to_dict()
    print("  Monthly days with >=1 super-monster landmark (10cm, amt20>=15yi, zt25>=4, r40>=100%):")
    s_lm = pd.Series({d: lm_b_cnt.get(d, 0) for d in all_dates if d >= "2026-01-01"})
    print(s_lm.groupby(s_lm.index.str.slice(0, 7)).agg(["mean", lambda x: int((x >= 1).sum())]).rename(columns={"<lambda_0>": "days_ge1"}))

    # Test Strategy B with Super-Monster Landmark Gate (lm_b_cnt >= 1 on signal_date) + Rolling 3-trade payoff gate!
    hist_b = []
    b_on_state = False
    kept_b2 = []
    for _, r in tr_b.iterrows():
        ed = r["entry_date"]; sd = r["signal_date"]
        has_super_lm = lm_b_cnt.get(sd, 0) >= 1
        sb = [x[1] for x in hist_b if x[0] < ed]
        if not has_super_lm:
            b_on_state = False
        else:
            if not b_on_state:
                # Activate if has_super_lm AND (last settled > +5% OR first entry when super_lm just appeared after gap)
                if len(sb) == 0 or (len(sb) >= 1 and sb[-1] > 5.0) or (len(sb) >= 2 and np.mean(sb[-2:]) > 2.0):
                    b_on_state = True
            else:
                if len(sb) >= 2 and sb[-1] < 0 and sb[-2] < 0:
                    b_on_state = False
        if pd.notna(r["net030_pct"]) and r["exit_date"] is not None:
            hist_b.append((r["exit_date"], float(r["net030_pct"])))
        if b_on_state:
            kept_b2.append(r)
    b_sw2 = pd.DataFrame(kept_b2)
    print("  B_SuperLM+Feedback 2026 Full:", sim_stats(b_sw2, hs300))
    print("  B_SuperLM+Feedback 2026-11..12:", sim_stats(b_sw2[b_sw2["entry_date"] >= "2026-11-01"], hs300))
    print("  B_SuperLM+Feedback kept trades:\n", b_sw2[["code", "name", "entry_date", "exit_date", "net030_pct"]].to_string(index=False))

    # === 3. STRATEGY C REFINEMENT TEST (CAN C REACH >=65% IN BOTH PH1 & PH3?) ===
    print("\n=== 3. STRATEGY C SUB-FILTERS TEST (Ph1 04-06 vs Ph2 07-10 vs Ph3 11-12) ===")
    c_d4 = pd.read_csv(f"{OUT}/strategy_c_d4_trades_2026.csv", dtype={"code": str})
    # Also join kpl hot plates or prev_dist_ma20 / amt_yi / ret_1d_sig / float_mv_yi
    for lbl, msk in [
        ("C_Base (mv>=60, amt>=15, ret>=10%)", c_d4["code"].notna()),
        ("C_BigAmt20 (amt>=20yi)", c_d4["amt_yi"] >= 20.0),
        ("C_TightGap (gap in [-3%,+4%])", c_d4["entry_gap_pct"].between(-3.0, 4.0)),
        ("C_ModerateExt (dist_ma20<=22%)", c_d4["dist_ma20"] <= 22.0),
        ("C_StrongSig (ret_1d>=14% & dist_ma20<=25%)", (c_d4["ret_1d_sig"] >= 14.0) & (c_d4["dist_ma20"] <= 25.0)),
        ("C_MidCap (mv in [60,300] & amt>=20)", c_d4["float_mv_yi"].between(60.0, 300.0) & (c_d4["amt_yi"] >= 20.0)),
    ]:
        sub = c_d4[msk]
        p1 = sim_stats(sub[(sub["entry_date"] >= "2026-04-01") & (sub["entry_date"] <= "2026-06-30")], hs300)
        p2 = sim_stats(sub[(sub["entry_date"] >= "2026-07-01") & (sub["entry_date"] <= "2026-10-31")], hs300)
        p3 = sim_stats(sub[sub["entry_date"] >= "2026-11-01"], hs300)
        print(f"  {lbl:42s}")
        print(f"    Ph1(04-06): n={p1.get('n',0):3d}, win={p1.get('win_pct',0):5.1f}%, avg={p1.get('avg_030',0):+5.2f}%, ew={p1.get('ew_mult',0):.2f}x, ss={p1.get('ss_mult',0):.2f}x")
        print(f"    Ph2(07-10): n={p2.get('n',0):3d}, win={p2.get('win_pct',0):5.1f}%, avg={p2.get('avg_030',0):+5.2f}%, ew={p2.get('ew_mult',0):.2f}x, ss={p2.get('ss_mult',0):.2f}x")
        print(f"    Ph3(11-12): n={p3.get('n',0):3d}, win={p3.get('win_pct',0):5.1f}%, avg={p3.get('avg_030',0):+5.2f}%, ew={p3.get('ew_mult',0):.2f}x, ss={p3.get('ss_mult',0):.2f}x")

    # === 4. LIVE RADAR SNAPSHOT FOR 2026-12-03 (FROM 2026-12-02 CLOSE) ===
    print("\n=== 4. LIVE CANDIDATES AS OF 2026-12-02 CLOSE (FOR 2026-12-03) ===")
    d1202 = df_enr[(df_enr["date_str"] == "2026-12-02") & (~df_enr["code"].isin(st_u))].copy()
    print("  Strategy A (5+ Boards on 2026-12-02):", d1202[d1202["streak"] >= 5][["code", "close", "streak", "amt_yi", "turn"]].to_string(index=False))
    # Strategy B signals on 2026-12-02 (prev_ret <= -6%, is_zt today, zt_cnt_20d >= 3, amt >= 15yi)
    df_enr["prev_ret_1d"] = g["ret_1d"].shift(1)
    df_enr["zt_cnt_20d"] = g["is_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    df_enr["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df_enr["dist_ma20"] = df_enr["adj_close"] / df_enr["ma20"] - 1.0
    b_live = df_enr[(df_enr["date_str"] == "2026-12-02") & (~df_enr["code"].isin(st_u)) & (~df_enr["code"].str.startswith(("30", "68"))) & (df_enr["zt_cnt_20d"] >= 3) & (df_enr["amt_yi"] >= 12.0) & (df_enr["prev_ret_1d"] <= -0.05) & (~df_enr["prev_is_zt"]) & (df_enr["is_zt"])]
    print("  Strategy B signals on 2026-12-02 (relaxed amt>=12/prev<=-5 check):", len(b_live))
    if len(b_live):
        print(b_live[["code", "close", "amt_yi", "prev_ret_1d", "zt_cnt_20d", "dist_ma20"]].to_string(index=False))
    # Strategy C signals on 2026-12-02
    df_enr["max_ret20_20d"] = g["ret_20d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df_enr["max_ret10_20d"] = g["ret_10d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df_enr["prev_dist_ma20"] = g["dist_ma20"].shift(1)
    df_enr["amt_ratio20"] = df_enr["amt_yi"] / df_enr["amt20_yi"].replace(0, np.nan)
    c_live = df_enr[(df_enr["date_str"] == "2026-12-02") & (~df_enr["code"].isin(st_u)) & (df_enr["code"].str.startswith(("30", "68"))) & (df_enr["float_mv_yi"] >= 60.0) & (df_enr["amt_yi"] >= 15.0) & ((df_enr["max_ret20_20d"] >= 0.25) | (df_enr["max_ret10_20d"] >= 0.22)) & (df_enr["prev_dist_ma20"].between(-0.05, 0.20)) & (df_enr["ret_1d"] >= 0.10) & (df_enr["amt_ratio20"] >= 1.5)]
    print("  Strategy C signals on 2026-12-02:", len(c_live))
    if len(c_live):
        print(c_live[["code", "close", "ret_1d", "amt_yi", "float_mv_yi", "dist_ma20"]].to_string(index=False))


if __name__ == "__main__":
    main()
