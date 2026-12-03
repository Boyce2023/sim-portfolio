#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r1_r3_entry_exit.py — Rounds 1, 2, 3 (IS Anatomy, Entry Timing EOD vs T+1, High-WR Exit Tree PK + VAL Checkpoint 1).
STRICT LOCK: VAULT (>= 2025-07-01) PHYSICALLY EXCLUDED!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, VAL_PERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    # HARD VAULT LOCK: physically filter out >= 2025-07-01 in Rounds 1-9!
    df_locked = df_all[df_all["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_all
    assert df_locked["date"].max() <= "2025-06-30", "VAULT LOCK VIOLATION"

    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_locked["ti_hub"] = df_locked["date"].map(d["d2i"]).astype(np.int32)
    df_locked["j_hub"] = df_locked["code"].map(d["c2j"]).astype(np.int32)
    df_locked["buy_ti_hub"] = df_locked["ti_hub"]

    df_locked["sc_w2"], _ = compute_w2_14f_pro(df_locked)
    g16_base = (
        (df_locked["is_20"] == 0)
        & (df_locked["amt_t_yi"] >= 1.5)
        & (df_locked["true_veto_eod"] == 0)
        & (df_locked["days_listed_hub"] >= 180)
        & (df_locked["d8_mkt_ew_ret_5d"] > -0.03)
        & (df_locked["d8_mkt_zhaban_rate_t"] < 0.36)
    )
    df_is = df_locked[df_locked["date"] <= "2023-12-31"].copy().reset_index(drop=True)

    # ---------------- ROUND 1: IS Anatomy ----------------
    print("\n=== ROUND 1: IS Anatomy & Baseline Diagnosis ===")
    r1_sub = df_is[g16_base[df_is.index] & (df_is["sc_w2"] >= 85)].copy()
    r1_sub = simulate_exits_batch(sh, r1_sub, [("base_TP15D7", "X_TP_STALL_15_7", None)], is_eod=True)
    r1_eval = eval_d15_modern(r1_sub, "base_TP15D7_ret", "base_TP15D7_ex", "sc_w2", d["dates"], d["csi300_c"], IS_SUBPERIODS, costs_bps=(30,))
    print("Baseline W2_14F_Pro >=85 + G16 IS_20_23:", r1_eval["IS_20_23"]["costs"]["30bps"]["s1"])

    morph_stats = {}
    is_liq10 = df_is[(df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["true_veto_eod"] == 0)].copy()
    for mc in ("b1_eod", "b2_eod", "b4_eod", "b5_eod", "b6_cool_eod"):
        m_r = is_liq10.loc[is_liq10[mc] == 1, "r4_X_TP15_D7STALL_ret"].dropna()
        morph_stats[mc] = {
            "n": int(len(m_r)), "mean_pct": round(float(m_r.mean() * 100), 2),
            "med_pct": round(float(m_r.median() * 100), 2), "wr_pct": round(float((m_r > 0).mean() * 100), 1)
        }
    print("IS Morphologies:", morph_stats)

    # ---------------- ROUND 2: Entry Timing (EOD vs T+1 Open Weak-to-Strong) in IS ----------------
    print("\n=== ROUND 2: Entry Timing (EOD vs T+1 Open) in IS ===")
    r2_cand = df_is[(df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["true_veto_eod"] == 0) & (df_is["days_listed_hub"] >= 180) & (df_is["sc_w2"] >= 80)].copy()
    r2_cand = simulate_exits_batch(sh, r2_cand, [("eod_TP15D7", "X_TP_STALL_15_7", None)], is_eod=True)
    t1o_pool = r2_cand[(r2_cand["can_t1o"] == 1) & (r2_cand["true_veto_t1"] == 0)].copy()
    t1o_pool["buy_ti_hub"] = t1o_pool["ti_hub"] + 1
    t1o_pool = simulate_exits_batch(sh, t1o_pool, [("t1o_TP15D7", "X_TP_STALL_15_7", None)], is_eod=False)

    r2_results = {}
    # EOD variants
    for lbl, m_mask in [
        ("EOD_sc85_G16", (r2_cand["sc_w2"] >= 85) & (r2_cand["d8_mkt_ew_ret_5d"] > -0.03) & (r2_cand["d8_mkt_zhaban_rate_t"] < 0.36)),
        ("EOD_sc80_G16", (r2_cand["sc_w2"] >= 80) & (r2_cand["d8_mkt_ew_ret_5d"] > -0.03) & (r2_cand["d8_mkt_zhaban_rate_t"] < 0.36)),
    ]:
        ev = eval_d15_modern(r2_cand[m_mask], "eod_TP15D7_ret", "eod_TP15D7_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        r2_results[lbl] = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        r2_results[lbl]["ew_wr_pct"] = ev["IS_20_23"]["costs"]["30bps"]["ew_wr_pct"]
        r2_results[lbl]["ew_mean_pct"] = ev["IS_20_23"]["costs"]["30bps"]["ew_mean_pct"]

    # T+1 Open variants
    g16_t1 = (t1o_pool["d8_mkt_ew_ret_5d"] > -0.03) & (t1o_pool["d8_mkt_zhaban_rate_t"] < 0.36)
    for lbl, m_mask in [
        ("T1O_sc85_all", g16_t1 & (t1o_pool["sc_w2"] >= 85)),
        ("T1O_sc85_gap_neg3_pos4", g16_t1 & (t1o_pool["sc_w2"] >= 85) & (t1o_pool["gap_t1"].between(-0.03, 0.04))),
        ("T1O_sc85_w2s_0_to_4", g16_t1 & (t1o_pool["sc_w2"] >= 85) & (t1o_pool["gap_t1"].between(0.0, 0.04))),
        ("T1O_sc85_dip_neg4_0", g16_t1 & (t1o_pool["sc_w2"] >= 85) & (t1o_pool["gap_t1"].between(-0.04, 0.0))),
        ("T1O_sc80_w2s_etf_pos", g16_t1 & (t1o_pool["sc_w2"] >= 80) & (t1o_pool["gap_t1"].between(0.0, 0.045)) & (t1o_pool["t1o_rd50_etf_ex1000"] > 0)),
    ]:
        ev = eval_d15_modern(t1o_pool[m_mask], "t1o_TP15D7_ret", "t1o_TP15D7_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        r2_results[lbl] = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        r2_results[lbl]["ew_wr_pct"] = ev["IS_20_23"]["costs"]["30bps"]["ew_wr_pct"]
        r2_results[lbl]["ew_mean_pct"] = ev["IS_20_23"]["costs"]["30bps"]["ew_mean_pct"]

    for k, v in r2_results.items():
        print(f"  {k:24s}: n={v.get('n',0):3d} mult={v.get('mult',1):6.2f}x mean={v.get('mean_pct',0):+5.2f}% med={v.get('med_pct',0):+5.2f}% wr={v.get('wr_pct',0):5.1f}% plr={v.get('plr',0):.2f} ew_wr={v.get('ew_wr_pct',0):.1f}%")

    # ---------------- ROUND 3: High-Win-Rate Exit Tree PK (IS -> VAL Checkpoint 1) ----------------
    print("\n=== ROUND 3: High-Win-Rate Exit Tree PK (IS) ===")
    exit_specs = [
        ("X_TP15_D7_BASE", "X_TP_STALL_15_7", None),
        ("X_TP12_D5", "X_TP_STALL_12_5", None),
        ("X_TP10_D5", "X_TP_STALL_10_5", None),
        ("X_TP10_D4", "X_TP_STALL_10_4", {"stall_floor": 1.015, "stop_cap": 0.90}),
        ("X_TP8_D4", "X_TP_STALL_8_4", {"stall_floor": 1.015, "stop_cap": 0.90}),
        ("X_TP14_D5", "X_TP_STALL_14_5", None),
        ("X_BE6_TP14_D5", "X_BE_WIN_RIDE", {"tp": 0.14, "arm_h": 0.06, "be_floor": 1.01, "stall_day": 5}),
        ("X_BE7_TP15_D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
        ("X_BE5_TP12_D4", "X_BE_WIN_RIDE", {"tp": 0.12, "arm_h": 0.05, "be_floor": 1.008, "stall_day": 4}),
        ("X_BE8_TP16_D5", "X_BE_WIN_RIDE", {"tp": 0.16, "arm_h": 0.08, "be_floor": 1.02, "stall_day": 5}),
        ("X_SPL_7_16_D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ("X_SPL_8_18_D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.50, "be_floor": 1.01, "stall_day": 5}),
        ("X_SPL_6_15_D4", "X_SPLIT_LADDER", {"tp1": 0.06, "tp2": 0.15, "w1": 0.50, "be_floor": 1.005, "stall_day": 4}),
        ("X_SPL_9_20_D5", "X_SPLIT_LADDER", {"tp1": 0.09, "tp2": 0.20, "w1": 0.50, "be_floor": 1.015, "stall_day": 5}),
        ("X_ZTU_10_25_D5", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.10, "tp_zt": 0.25, "stall_day": 5}),
        ("X_ZTU_12_25_D5", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.12, "tp_zt": 0.25, "stall_day": 5}),
    ]
    # Evaluate on BOTH broad IS (sc_w2 >= 75 + G16, large N!) and tight IS (sc_w2 >= 85 + G16)
    g16_is = g16_base[df_is.index]
    r3_broad = df_is[g16_is & (df_is["sc_w2"] >= 75)].copy().reset_index(drop=True)
    r3_broad = simulate_exits_batch(sh, r3_broad, exit_specs, is_eod=True)

    r3_is_table = []
    for pfx, _, _ in exit_specs:
        ev_85 = eval_d15_modern(r3_broad[r3_broad["sc_w2"] >= 85], f"{pfx}_ret", f"{pfx}_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        ev_75 = eval_d15_modern(r3_broad, f"{pfx}_ret", f"{pfx}_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        s1_85 = ev_85["IS_20_23"]["costs"]["30bps"]["s1"]
        ew_75 = ev_75["IS_20_23"]["costs"]["30bps"]
        row = {
            "exit": pfx,
            "s85_n": s1_85["n"], "s85_wr": s1_85["wr_pct"], "s85_mean": s1_85["mean_pct"],
            "s85_med": s1_85["med_pct"], "s85_plr": s1_85["plr"], "s85_mult": s1_85["mult"],
            "s85_mdd": s1_85["mdd_pct"], "s85_hold": s1_85["avg_hold"],
            "ew75_wr": ew_75["ew_wr_pct"], "ew75_mean": ew_75["ew_mean_pct"], "ew75_med": ew_75["ew_med_pct"],
        }
        r3_is_table.append(row)
        print(f"  {pfx:15s} | S85: n={row['s85_n']:2d} wr={row['s85_wr']:5.1f}% mean={row['s85_mean']:+5.2f}% med={row['s85_med']:+5.2f}% mult={row['s85_mult']:5.2f}x mdd={row['s85_mdd']:4.1f}% | EW75: wr={row['ew75_wr']:4.1f}% mean={row['ew75_mean']:+5.2f}%")

    # VAL Checkpoint 1 on Top 5 Exits + Baseline
    top_val_exits = ["X_TP15_D7_BASE", "X_TP12_D5", "X_BE6_TP14_D5", "X_BE7_TP15_D5", "X_SPL_7_16_D5", "X_SPL_8_18_D5", "X_ZTU_10_25_D5"]
    val_specs = [x for x in exit_specs if x[0] in top_val_exits]
    df_val = df_locked[(df_locked["date"] >= "2024-01-01") & (df_locked["date"] <= "2025-06-30")].copy()
    df_val = df_val[g16_base.loc[df_val.index] & (df_val["sc_w2"] >= 75)].copy().reset_index(drop=True)
    df_val = simulate_exits_batch(sh, df_val, val_specs, is_eod=True)
    print("\n=== VAL CHECKPOINT 1 (2024-01-01..2025-06-30 ex924) ===")
    r3_val_table = []
    for pfx, _, _ in val_specs:
        ev_85 = eval_d15_modern(df_val[df_val["sc_w2"] >= 85], f"{pfx}_ret", f"{pfx}_ex", "sc_w2", d["dates"], d["csi300_c"], {"VAL_EX924": VAL_PERIODS["VAL_EX924"]}, costs_bps=(30,))
        ev_75 = eval_d15_modern(df_val, f"{pfx}_ret", f"{pfx}_ex", "sc_w2", d["dates"], d["csi300_c"], {"VAL_EX924": VAL_PERIODS["VAL_EX924"]}, costs_bps=(30,))
        s1_85 = ev_85["VAL_EX924"]["costs"]["30bps"]["s1"]
        ew_75 = ev_75["VAL_EX924"]["costs"]["30bps"]
        row = {
            "exit": pfx, "val85_n": s1_85["n"], "val85_wr": s1_85["wr_pct"],
            "val85_mean": s1_85["mean_pct"], "val85_med": s1_85["med_pct"],
            "val85_mult": s1_85["mult"], "val85_mdd": s1_85["mdd_pct"],
            "val_ew75_wr": ew_75["ew_wr_pct"], "val_ew75_mean": ew_75["ew_mean_pct"],
        }
        r3_val_table.append(row)
        print(f"  {pfx:15s} | VAL85: n={row['val85_n']:2d} wr={row['val85_wr']:5.1f}% mean={row['val85_mean']:+5.2f}% med={row['val85_med']:+5.2f}% mult={row['val85_mult']:5.2f}x | EW75: wr={row['val_ew75_wr']:4.1f}% mean={row['val_ew75_mean']:+5.2f}%")

    # Save Rounds 1-3 into rounds_ledger.json
    ledger = {
        "strategy_id": "E2_500VEC_20261203",
        "rounds": [
            {"round": 1, "name": "IS Anatomy & Baseline Diagnosis", "baseline_is20_23_s1": r1_eval["IS_20_23"]["costs"]["30bps"]["s1"], "morphologies_is": morph_stats},
            {"round": 2, "name": "Entry Timing (EOD 14:55 vs T+1 09:25 Open) in IS", "entry_compare_is": r2_results},
            {"round": 3, "name": "High-Win-Rate Exit Tree PK (IS) + VAL Checkpoint 1", "is_pk": r3_is_table, "val_cp1": r3_val_table},
        ],
    }
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R1-R3 Done] Elapsed {time.time()-t0:.1f}s. Logged -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
