#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Backfill missing 5m intraday bars for all 9 strategies from Baostock (D12: zero yfinance)."""
import os
import sys
import time
import pickle
import sqlite3
import pandas as pd
import baostock as bs

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{SIM}/backtests_astock/open_miss_pullback_audit_20261202"
os.makedirs(OUT, exist_ok=True)
OUT_PQ = f"{OUT}/baostock_5m_backfill.parquet"

sys.path.insert(0, f"{SIM}/backtests_astock/v22_fangong_scorecard_20261201")
import _small_sample_audit as ssa


def collect_local_5m_keys() -> set[tuple[str, str]]:
    keys = set()
    for p, dc in [
        (f"{SIM}/data/all_strategies_5m_complete_pit.parquet", "date"),
        (f"{SIM}/backtests_astock2/data_5y/cand_3to4_5m_bars.parquet", "date"),
        (f"{SIM}/backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet", "date"),
        (f"{SIM}/output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet", "date"),
        (f"{SIM}/backtests_astock2/_archive/20261116/old_phase1_phase2_supersede/p2_4to5/cand_4to5_5m_bars.parquet", "date"),
        (f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet", "dt"),
        (f"{SIM}/backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet", "dt"),
    ]:
        df = pd.read_parquet(p, columns=["c6", dc])
        keys |= set(zip(df["c6"].astype(str).str[:6].str.zfill(6), df[dc].astype(str).str[:10]))
    con = sqlite3.connect(f"file:{SIM}/backtests_astock2/data_5y/firstboard_5m_5y_pit.db?mode=ro", uri=True)
    keys |= set((str(r[0]).zfill(6), str(r[1])[:10]) for r in con.execute("SELECT DISTINCT sec_code, trade_date FROM firstboard_5m_kline").fetchall())
    con.close()
    if os.path.exists(OUT_PQ):
        prev = pd.read_parquet(OUT_PQ, columns=["c6", "date"])
        keys |= set(zip(prev["c6"].astype(str).str[:6].str.zfill(6), prev["date"].astype(str).str[:10]))
    return keys


def collect_needed_pairs() -> set[tuple[str, str]]:
    need = set()
    # 1. 1to2 V20 ledger + v22_pass + part2
    l12 = pd.read_csv(f"{SIM}/output/six_strategies_v20_upgrade_20261124/partA_10cm_upgrades/ledger_1to2_v20_cand.csv")
    need |= set(zip(l12["code"].astype(str).str.zfill(6), l12["buy_date"].astype(str).str[:10]))
    # 2. 2to3 >=90
    p23 = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part2_2to3_pry/pool_2to3_full_clean.csv")
    p23 = p23[p23["base_score"] >= 90]
    need |= set(zip(p23["code"].astype(str).str.zfill(6), p23["buy_date"].astype(str).str[:10]))
    l23 = pd.read_csv(f"{SIM}/backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_2to3_v21_opt_std90_clean.csv")
    need |= set(zip(l23["code"].astype(str).str.zfill(6), l23["buy_date"].astype(str).str[:10]))
    # 3. 3to4 >=90
    p34 = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part1_3to4_high/pool_3to4_full_clean.csv")
    p34 = p34[p34["base_score"] >= 90]
    need |= set(zip(p34["code"].astype(str).str.zfill(6), p34["buy_date"].astype(str).str[:10]))
    # 4. 4to5 SJ114_raw + slot
    with open(f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        d45 = pickle.load(f)["ledgers"]["SJ114_E4_DtDefer"]["raw"]
    need |= set(zip(d45["code"].astype(str).str.zfill(6), d45["buy_date"].astype(str).str[:10]))
    # 5. 5ban: G3_Base_All single_slot + G3_Lock50 + G3_SoleHighest_Lock50 + aux_5board
    g3 = pd.read_parquet(f"{SIM}/backtests_astock2/rd048_4small_gems_polish_integration_20261126/wave1a_gem1_gem3/rd048_gem3_trades.parquet")
    g3_sub = g3[((g3["variant"] == "G3_Base_All") & g3["is_single_slot"]) | (g3["variant"].isin(["G3_Lock50", "G3_SoleHighest_Lock50"]))]
    need |= set(zip(g3_sub["code"].astype(str).str.zfill(6), g3_sub["buy_date"].astype(str).str[:10]))
    aux = pd.read_csv(f"{SIM}/backtests_astock/clean_rebacktest_20261116/partC_aux/ledger_aux_5board.csv")
    need |= set(zip(aux["code"].astype(str).str.zfill(6), aux["buy_date"].astype(str).str[:10]))
    # 6. pry >=165 (all 435) + ledger 16
    ppr = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part2_2to3_pry/pool_pry_full_clean.csv")
    ppr = ppr[ppr["base_score"] >= 165]
    need |= set(zip(ppr["code"].astype(str).str.zfill(6), ppr["buy_date"].astype(str).str[:10]))
    lpr = pd.read_csv(f"{SIM}/backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_pry_v21_ss165_clean.csv")
    need |= set(zip(lpr["code"].astype(str).str.zfill(6), lpr["buy_date"].astype(str).str[:10]))
    # 7. 20cm A76/S82 + high >=88
    ph = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part1_3to4_high/pool_high_full_clean.csv")
    ph = ph[ph["base_score"] >= 88]
    need |= set(zip(ph["code"].astype(str).str.zfill(6), ph["buy_date"].astype(str).str[:10]))
    # 8. fangong Tape17, Union22 (Top 3 & Top 5) & Live
    fg_w = pd.read_parquet(f"{SIM}/backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    for coh, rcol, icol in [
        ("Base_Tape17", "ret_h5", "im_4x_h5"),
        ("Base_Union22", "ret_h5", "im_4x_h5"),
        ("Live_Holdout_20261127", "ret_h1", "im_4x_h3"),
    ]:
        sub = fg_w[(fg_w["cohort"] == coh) & (fg_w["p_gate"] == 0)]
        ev = ssa.eval_scorecard_waves(sub, "M4_PureTape_Integer", top_k=5, ret_col=rcol, idx4x_col=icol)
        pk = ev["picks_df"]
        if not pk.empty:
            need |= set(zip(pk["code6"].astype(str).str.zfill(6), pk["buy_date"].astype(str).str[:10]))
    # 9. v22_trades_champion + v22_7strats_v3_wide v22_pass
    v22c = pd.read_csv(f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv")
    need |= set(zip(v22c["code"].astype(str).str.zfill(6), v22c["buy_date"].astype(str).str[:10]))
    v22w = pd.read_parquet(f"{SIM}/backtests_astock/v22_cross_v3_fusion_20261201/data/v22_7strats_v3_wide.parquet")
    v22p = v22w[v22w["v22_pass"] == True]
    need |= set(zip(v22p["code6"].astype(str).str.zfill(6), v22p["buy_date"].astype(str).str[:10]))
    return need


def to_bs(c6: str) -> str:
    return ("sh." if c6.startswith("6") else "sz.") + c6


def main():
    t0 = time.time()
    keys_5m = collect_local_5m_keys()
    need = collect_needed_pairs()
    miss = sorted(need - keys_5m)
    print(f"Total needed={len(need)}, already local={len(need) - len(miss)}, missing={len(miss)}", flush=True)
    if not miss:
        print("Nothing missing!")
        return

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {lg.error_msg}")

    rows = []
    fail = []
    for i, (c6, dt) in enumerate(miss, 1):
        rs = bs.query_history_k_data_plus(
            to_bs(c6),
            "date,time,code,open,high,low,close,volume,amount",
            start_date=dt,
            end_date=dt,
            frequency="5",
            adjustflag="3",
        )
        got = 0
        if rs.error_code == "0":
            while rs.next():
                r = rs.get_row_data()
                # time: YYYYMMDDHHMMSS000
                tm = str(r[1])
                hhmm = tm[8:12] if len(tm) >= 12 else ""
                rows.append({
                    "c6": c6,
                    "date": str(r[0])[:10],
                    "time": tm,
                    "hhmm": hhmm,
                    "hhmm_int": int(hhmm) if hhmm.isdigit() else 0,
                    "open": float(r[3]),
                    "high": float(r[4]),
                    "low": float(r[5]),
                    "close": float(r[6]),
                    "volume": float(r[7] or 0),
                    "amount": float(r[8] or 0),
                })
                got += 1
        if got == 0:
            fail.append((c6, dt))
        if i % 100 == 0 or i == len(miss):
            print(f"  progress {i}/{len(miss)} ({time.time()-t0:.1f}s), rows={len(rows)}, fail={len(fail)}", flush=True)

    bs.logout()
    df_new = pd.DataFrame(rows)
    if os.path.exists(OUT_PQ) and not df_new.empty:
        df_old = pd.read_parquet(OUT_PQ)
        df_new = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(["c6", "date", "hhmm_int"]).reset_index(drop=True)
    if not df_new.empty:
        df_new.to_parquet(OUT_PQ, index=False)
    print(f"Done in {time.time()-t0:.1f}s. Saved {len(df_new)} rows to {OUT_PQ}. Failed pairs ({len(fail)}): {fail[:10]}")


if __name__ == "__main__":
    main()
