#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5_final_audit_and_verify.py
Final adversarial audit on F1 (20cm ZT + Institutional LHB Net Buy >= 0.8yi):
  1. CYB (300/301) vs KCB (688/689) split
  2. Single-slot tie-breaker sensitivity (by inst_net, by amt_yi desc, by amt_yi asc, non-overlapping daily cohort)
  3. 2021-2026 full historical context (yearly & 2026 monthly on D3 and D4) + simple causal eco-switch test
  4. Raw OHLCV + raw LHB verification of top 5 extreme trades (Q8)
  5. Build structured summary.json
"""
import json
import os
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"

from step2_native_archetype_sweep import load_aux, is_reg_blocked, simulate_exit, eval_stats
from step3_redteam_neighborhood import materialize_trades, report_line


def eval_tiebreak(tdf, hs300, sort_col="amt_yi", ascending=False):
    t = tdf[tdf["net030"].notna()].sort_values(["entry_date", sort_col], ascending=[True, ascending]).copy()
    if len(t) == 0:
        return {}
    slot = []
    free_d = ""
    same_ok = True
    for _, r in t.iterrows():
        ed = r["entry_date"]
        if (ed > free_d) or (same_ok and ed == free_d):
            slot.append(r)
            free_d = r["exit_date"]
            same_ok = ("open" in str(r["exit_reason"]).lower())
    sdf = pd.DataFrame(slot)
    eq_ss = np.cumprod(1.0 + sdf["net030"].values / 100.0)
    pk_ss = np.maximum.accumulate(np.insert(eq_ss, 0, 1.0))[1:]
    mdd_ss = float(np.max((pk_ss - eq_ss) / pk_ss) * 100.0)
    d_min, d_max = t["signal_date"].min(), t["exit_date"].max()
    hs_p = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0
    return {
        "ss_n": len(sdf),
        "ss_win": round(float((sdf["net030"] > 0).mean() * 100.0), 1),
        "ss_mult": round(float(eq_ss[-1]), 3),
        "ss_mdd": round(mdd_ss, 1),
        "ss_ex": round((float(eq_ss[-1]) - 1.0) * 100.0 - hs_p, 1),
    }


def eval_nonoverlap_cohort(tdf, hs300):
    t = tdf[tdf["net030"].notna()].sort_values("entry_date").copy()
    if len(t) == 0:
        return {}
    cohorts = []
    free_d = ""
    for ed, grp in t.groupby("entry_date"):
        if ed > free_d:
            cohorts.append((ed, grp["net030"].mean(), grp["exit_date"].max()))
            free_d = grp["exit_date"].max()
    eq = np.cumprod([1.0 + c[1] / 100.0 for c in cohorts])
    pk = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    mdd = float(np.max((pk - eq) / pk) * 100.0)
    d_min, d_max = t["signal_date"].min(), t["exit_date"].max()
    hs_p = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0
    return {
        "cohorts": len(cohorts),
        "win": round(float(np.mean([c[1] > 0 for c in cohorts]) * 100.0), 1),
        "mult": round(float(eq[-1]), 3),
        "mdd": round(mdd, 1),
        "ex": round((float(eq[-1]) - 1.0) * 100.0 - hs_p, 1),
    }


def main():
    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]

    # Load raw LHB & compute clean deduped inst_net_max_tid
    lhb_dir = f"{BASE}/backtest/2026-10-20-lhasa"
    lb = pd.read_parquet(f"{lhb_dir}/lhb_buy.parquet")
    ls = pd.read_parquet(f"{lhb_dir}/lhb_sell.parquet")
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] >= "2025-11-01"].copy()
    lhb["code"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb["is_3d"] = lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
    lhb = lhb.drop_duplicates(subset=["date_str", "code", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
    per_tid = lhb.groupby(["date_str", "code", "TRADE_ID", "is_3d"]).agg(
        inst_net=("NET", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
    ).reset_index()
    lhb_max = per_tid.groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_max_tid")

    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet").sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df = df.merge(lhb_max, on=["date_str", "code"], how="left")
    df["lhb_inst_net_yi"] = df["inst_net_max_tid"].fillna(0.0)
    g = df.groupby("ticker", sort=False)
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
    df["next_open_raw"] = g["open"].shift(-1)

    g_map = {tk: grp.reset_index(drop=True) for tk, grp in df.groupby("ticker", sort=False)}
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    cand = df[
        (df["date_str"] >= "2026-01-01")
        & (df["date_str"] <= "2026-12-01")
        & (~df["is_st"])
        & (df["list_days"] > 20)
        & (df["next_open_raw"] > 0)
        & (~df["next_is_yizi"])
    ].copy()
    cand["reg_blocked"] = [is_reg_blocked(c6, ed, reg_events, zd_intervals)[0] for c6, ed in zip(cand["code"].values, cand["next_date"].values)]

    sub_f1 = cand[(cand["board"] == "20cm") & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])].copy()
    t_d3 = materialize_trades(sub_f1, g_map, date_pos, idx_maps, severe_resets, "D3", 4)
    t_d4 = materialize_trades(sub_f1, g_map, date_pos, idx_maps, severe_resets, "D4", 4)

    print("=== 1. F1 (20cm ZT + Inst >= 0.8yi) CYB (30) vs KCB (68) SPLIT ===")
    for ex_lbl, tdf in [("D3", t_d3), ("D4", t_d4)]:
        for pfx, nm in [("30", "CYB"), ("68", "KCB")]:
            s10 = tdf[(tdf["entry_date"] >= "2026-10-01") & (tdf["code"].str.startswith(pfx))]
            s07 = tdf[(tdf["entry_date"] >= "2026-07-01") & (tdf["code"].str.startswith(pfx))]
            report_line(f"{ex_lbl} {nm} 10-12", s10, hs300, "2026-10-01")
            report_line(f"{ex_lbl} {nm} 07-12", s07, hs300, "2026-07-01")

    print("\n=== 2. F1 TIE-BREAKER & NON-OVERLAPPING COHORT ROBUSTNESS (10-12 & 07-12) ===")
    for ex_lbl, tdf in [("D3", t_d3), ("D4", t_d4)]:
        for win_lbl, d0 in [("10-12", "2026-10-01"), ("07-12", "2026-07-01")]:
            sub = tdf[tdf["entry_date"] >= d0]
            print(f"  {ex_lbl} {win_lbl}:")
            print("    by amt_yi desc   :", eval_tiebreak(sub, hs300, "amt_yi", False))
            print("    by amt_yi asc    :", eval_tiebreak(sub, hs300, "amt_yi", True))
            print("    by inst_net desc :", eval_tiebreak(sub, hs300, "lhb_inst_net_yi", False))
            print("    by entry_open asc:", eval_tiebreak(sub, hs300, "entry_open_pct", True))
            print("    cohort EW        :", eval_nonoverlap_cohort(sub, hs300))

    print("\n=== 3. F1 D3 MONTHLY 2026 & SIMPLE ECO-SWITCH ===")
    t_d3["ym"] = t_d3["entry_date"].str[:7]
    for ym, grp in t_d3.groupby("ym"):
        report_line(f"D3 Month {ym}", grp, hs300, "2026-01-01")

    # Test simple causal eco-switch on F1 D3 & D4:
    # Eco-ON if trailing 20 trading days across ALL 20cm ZT + Inst >= 0.8yi settled trades has mean > 0 (or >= 4 settled with win >= 50%), OR if trailing 3 settled trades did NOT have >=2 losses with mean < -2%!
    # Wait: let's test the exact symmetric mirror of Strategy A's causal switch:
    # Switch OFF if last 3 settled trades had >=2 losses AND mean < 0 (or last 2 consecutive losses both < -3%); resume once paper-simulated settled trade > +3% (or 15 trading days cool-down with no recent loss)!
    def run_sym_switch(tdf):
        t = tdf[tdf["net030"].notna()].sort_values(["entry_date", "amt_yi"], ascending=[True, False]).reset_index(drop=True)
        hist = []  # (exit_date, net030)
        kept, skipped = [], []
        is_off_state = False
        for _, r in t.iterrows():
            ed = r["entry_date"]
            settled = [x for x in hist if x[0] < ed]
            if not is_off_state:
                if len(settled) >= 3:
                    l3 = settled[-3:]
                    if sum(1 for x in l3 if x[1] > 0) <= 1 and np.mean([x[1] for x in l3]) < 0:
                        is_off_state = True
                if len(settled) >= 2 and settled[-1][1] < -3.0 and settled[-2][1] < -3.0:
                    is_off_state = True
            else:
                # Re-open as soon as a paper trade settles > +3% OR last 2 paper trades average > +1%
                if len(settled) >= 1 and settled[-1][1] > 3.0:
                    is_off_state = False
                elif len(settled) >= 2 and np.mean([settled[-1][1], settled[-2][1]]) > 1.0:
                    is_off_state = False
            hist.append((r["exit_date"], float(r["net030"])))
            if is_off_state:
                skipped.append(r)
            else:
                kept.append(r)
        return pd.DataFrame(kept), pd.DataFrame(skipped)

    for ex_lbl, tdf in [("D3", t_d3), ("D4", t_d4)]:
        k, sk = run_sym_switch(tdf)
        report_line(f"F1 {ex_lbl} Full 2026 NO-SW", tdf, hs300, "2026-01-01")
        report_line(f"F1 {ex_lbl} Full 2026 WITH-SW", k, hs300, "2026-01-01")
        report_line(f"F1 {ex_lbl} 07-12 NO-SW", tdf, hs300, "2026-07-01")
        report_line(f"F1 {ex_lbl} 07-12 WITH-SW", k, hs300, "2026-07-01")
        report_line(f"F1 {ex_lbl} 10-12 NO-SW", tdf, hs300, "2026-10-01")
        report_line(f"F1 {ex_lbl} 10-12 WITH-SW", k, hs300, "2026-10-01")

    print("\n=== 4. RAW OHLCV & LHB VERIFICATION OF TOP 5 EXTREME TRADES (Q8) ===")
    # Check raw a_daily.parquet and raw lhb_buy/sell.parquet for F1 D4 07-12 top 3 winners & worst 2 losers
    sub07 = t_d4[(t_d4["entry_date"] >= "2026-07-01") & (t_d4["net030"].notna())].sort_values("net030", ascending=False)
    extremes = pd.concat([sub07.head(3), sub07.tail(2)])
    raw_daily = pd.read_parquet(f"{BASE}/data/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "high", "low", "close", "amount", "qfq_factor"])
    raw_daily["date_str"] = raw_daily["date"].dt.strftime("%Y-%m-%d")
    for _, r in extremes.iterrows():
        tk, sd, ed, xd = r["ticker"], r["signal_date"], r["entry_date"], r["exit_date"]
        c6 = r["code"]
        rd = raw_daily[(raw_daily["ticker"] == tk) & (raw_daily["date_str"].isin([sd, ed, xd]))][["date_str", "open", "close", "amount", "qfq_factor"]]
        rlhb = lhb[(lhb["code"] == c6) & (lhb["date_str"] == sd) & (lhb["is_inst"])][["TRADE_ID", "EXPLANATION", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"]]
        print(f"\n  [EXTREME CHECK] {tk} {r['name']} sig={sd} ent={ed} ex={xd} net030={r['net030']}% inst={r['lhb_inst_net_yi']}yi")
        print("  Raw a_daily rows:\n", rd.to_string(index=False))
        print("  Raw LHB inst rows:\n", rlhb.to_string(index=False))


if __name__ == "__main__":
    main()
