#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round2_entry_surgery.py — Round 2: True Monster Stratification, Entry Morphology PK,
10cm vs 20cm Split vs Combine, and Buy-Day Liquidity Floor Surgery (Strictly IS ONLY!).
Never touches VAL or VAULT. Logs Round 2 into rounds_ledger.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _exits_10r import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
IS_ONLY = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}


def summarize_slice(df_sub: pd.DataFrame, ret_col: str, ex_col: str, rank_col: str, dates: np.ndarray, csi: np.ndarray, bps: int) -> dict[str, Any]:
    if len(df_sub) < 5:
        return {"n_cand": len(df_sub), "s1_n": 0}
    ev = eval_d15_modern(df_sub, ret_col, ex_col, rank_col, dates, csi, IS_ONLY, costs_bps=(bps,))
    r20 = ev["IS_20_23"]
    r21 = ev["IS_21_23"]
    if r20.get("days", 0) == 0:
        return {"n_cand": len(df_sub), "s1_n": 0}
    c20 = r20["costs"][f"{bps}bps"]
    c21 = r21["costs"][f"{bps}bps"] if r21.get("days", 0) > 0 else {"s1": {"mult": 1.0, "ex3_mult": 1.0}, "ew_mult": 1.0}
    return {
        "n_cand": int(len(df_sub)),
        "med_amt_yi": round(float(df_sub["amt_t_yi"].median()), 2),
        "ew_days": c20["ew_days"],
        "ew_mean": c20["ew_mean_pct"],
        "ew_mult_20_23": c20["ew_mult"],
        "ew_mult_21_23": c21["ew_mult"],
        "s1_n": c20["s1"]["n"],
        "s1_wr": c20["s1"]["wr_pct"],
        "s1_plr": c20["s1"]["plr"],
        "s1_mult_20_23": c20["s1"]["mult"],
        "s1_ex3_20_23": c20["s1"]["ex3_mult"],
        "s1_mult_21_23": c21["s1"]["mult"],
        "s1_ex3_21_23": c21["s1"]["ex3_mult"],
        "s1_mdd": c20["s1"]["mdd_pct"],
        "s1_hold": c20["s1"]["avg_hold"],
    }


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(CACHE_DIR / "modern_candidates.parquet")
    df_is = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31")].copy()
    print(f"=== ROUND 2: ENTRY MORPHOLOGY, MONSTER TIER, 10cm/20cm, LIQUIDITY (IS n={len(df_is)}) ===")

    # Simulate X_T5_CLOSE, X_TP15, X_TP25, X_WAVE2_TRAIL for EOD and T1O in IS
    eod_mask = (df_is["is_v2_eod"] == 1) | (df_is["b6_cool_eod"] == 1)
    t1o_mask = (df_is["b1_t1"] == 1) | (df_is["b3_zt_t1"] == 1) | (df_is["b5_t1"] == 1)

    df_eod = df_is[eod_mask & (df_is["true_veto_eod"] == 0)].copy()
    df_eod["buy_ti"] = df_eod["ti"]
    df_eod = simulate_exits_batch(sh, df_eod, ["X_T5_CLOSE", "X_TP15", "X_TP25", "X_WAVE2_TRAIL"], is_eod=True)

    df_t1o = df_is[t1o_mask & (df_is["true_veto_t1"] == 0)].copy()
    df_t1o["buy_ti"] = df_t1o["t1"]
    df_t1o = simulate_exits_batch(sh, df_t1o, ["X_T5_CLOSE", "X_TP15", "X_WAVE2_TRAIL"], is_eod=False)

    # 1. Entry Morphology PK (both Bare & High-Score >=85 with X_WAVE2_TRAIL & X_TP15)
    print("\n--- 1A. Entry Morphology PK (Bare True Monster Pool, no score filter, 30bps EOD vs 80bps T1O) ---")
    morph_tests = [
        ("B1_DRY_DIP_EOD", df_eod[df_eod["b1_eod"] == 1], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("B2_RECLAIM_MA5_EOD", df_eod[df_eod["b2_eod"] == 1], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("B4_PRESS_ABN_EOD", df_eod[df_eod["b4_eod"] == 1], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("B5_BIGCAP_DIV_EOD", df_eod[df_eod["b5_eod"] == 1], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("B6_COOL_EXTRA_EOD", df_eod[df_eod["b6_cool_eod"] == 1], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("V2_POOL_EOD", df_eod[df_eod["is_v2_eod"] == 1], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("ALL_EOD_B1..B6", df_eod, "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", 30),
        ("B1_DRY_DIP_T1O", df_t1o[df_t1o["b1_t1"] == 1], "t1o_X_WAVE2_TRAIL_ret", "t1o_X_WAVE2_TRAIL_ex", 80),
        ("B3_ZT_DIV_T1O", df_t1o[(df_t1o["b3_zt_t1"] == 1) & (df_t1o["gap_t1"].between(-0.05, 0.03))], "t1o_X_WAVE2_TRAIL_ret", "t1o_X_WAVE2_TRAIL_ex", 80),
        ("B5_BIGCAP_T1O", df_t1o[df_t1o["b5_t1"] == 1], "t1o_X_WAVE2_TRAIL_ret", "t1o_X_WAVE2_TRAIL_ex", 80),
    ]
    m_bare_rows = []
    for nm, sub, rc, ec, bps in morph_tests:
        nr = (1.0 + sub[rc].dropna().to_numpy(float)) * (1.0 - bps / 10000.0) - 1.0
        nr_tp = (1.0 + sub[rc.replace("WAVE2_TRAIL", "TP15")].dropna().to_numpy(float)) * (1.0 - bps / 10000.0) - 1.0
        m_bare_rows.append({
            "morph": nm, "bps": bps, "n": len(sub), "med_amt": round(float(sub["amt_t_yi"].median()), 2) if len(sub) else 0,
            "w2tr_mean%": round(float(nr.mean() * 100), 2) if len(nr) else None,
            "w2tr_wr%": round(float((nr > 0).mean() * 100), 1) if len(nr) else None,
            "tp15_mean%": round(float(nr_tp.mean() * 100), 2) if len(nr_tp) else None,
            "tp15_wr%": round(float((nr_tp > 0).mean() * 100), 1) if len(nr_tp) else None,
        })
    print(pd.DataFrame(m_bare_rows).to_string(index=False))

    print("\n--- 1B. Entry Morphology PK on Scored Pool (Wide_12F >= 85, EOD 30bps, X_WAVE2_TRAIL) ---")
    scored85 = df_eod[df_eod["sc_wide_12f"] >= 85].copy()
    morph_sc_rows = []
    for nm, msk in [
        ("B1_DRY_DIP_EOD", scored85["b1_eod"] == 1),
        ("B2_RECLAIM_MA5_EOD", scored85["b2_eod"] == 1),
        ("B4_PRESS_ABN_EOD", scored85["b4_eod"] == 1),
        ("B5_BIGCAP_DIV_EOD", scored85["b5_eod"] == 1),
        ("B6_COOL_EXTRA_EOD", scored85["b6_cool_eod"] == 1),
        ("V2_POOL (B1|B2|B4|B5)", scored85["is_v2_eod"] == 1),
        ("EXPANDED (B1..B6)", pd.Series(True, index=scored85.index)),
    ]:
        st = summarize_slice(scored85[msk], "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", "sc_wide_12f", dates, csi, 30)
        morph_sc_rows.append({"morph": nm, **st})
    print(pd.DataFrame(morph_sc_rows).to_string(index=False))

    # 2. True Monster 4-Tier Stratification (Wide_12F >= 85, EOD)
    print("\n--- 2. True Monster 4-Tier Stratification (Wide_12F >= 85 & >= 80, X_WAVE2_TRAIL, 30bps) ---")
    tier_rows = []
    for thr in (80, 85):
        base_t = df_eod[(df_eod["sc_wide_12f"] >= thr) & (df_eod["is_v2_eod"] == 1)]
        for tnm, col in [
            ("ALL_TIERS", None),
            ("M_HIGH_BOARD", "m_high_board"),
            ("M_TREND_MONSTER", "m_trend_monster"),
            ("M_BIG_CAPACITY", "m_big_capacity"),
            ("M_LEADER_PLATE", "m_leader_plate"),
        ]:
            sub = base_t if col is None else base_t[base_t[col] == 1]
            st = summarize_slice(sub, "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", "sc_wide_12f", dates, csi, 30)
            tier_rows.append({"thr": thr, "tier": tnm, **st})
    print(pd.DataFrame(tier_rows).to_string(index=False))

    # 3. 10cm vs 20cm Split vs Combine
    print("\n--- 3. 10cm Mainboard vs 20cm (300/301/688/689) Split vs Combine (IS, 30bps) ---")
    board_rows = []
    for thr in (80, 85, 90):
        base_b = df_eod[(df_eod["sc_wide_12f"] >= thr)]
        for bnm, msk in [("10cm_only", base_b["is_20"] == 0), ("20cm_only", base_b["is_20"] == 1), ("Combined_all", pd.Series(True, index=base_b.index))]:
            for ex_nm, rc, ec in [("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"), ("X_W2TR", "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex")]:
                st = summarize_slice(base_b[msk], rc, ec, "sc_wide_12f", dates, csi, 30)
                board_rows.append({"thr": thr, "board": bnm, "exit": ex_nm, **st})
    print(pd.DataFrame(board_rows).to_string(index=False))

    # 4. Buy-Day Minimum Liquidity Floor PK
    print("\n--- 4. Buy-Day Minimum Liquidity Floor (amt_t_yi >= X, 10cm & Combined, >=85, X_W2TR, 30bps & 50bps) ---")
    liq_rows = []
    for b_lbl, b_msk in [("10cm_only", df_eod["is_20"] == 0), ("All_boards", pd.Series(True, index=df_eod.index))]:
        for min_a in (0.5, 1.0, 1.5, 2.0, 3.0):
            sub = df_eod[(df_eod["sc_wide_12f"] >= 85) & b_msk & (df_eod["amt_t_yi"] >= min_a)]
            st30 = summarize_slice(sub, "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", "sc_wide_12f", dates, csi, 30)
            st50 = summarize_slice(sub, "eod_X_WAVE2_TRAIL_ret", "eod_X_WAVE2_TRAIL_ex", "sc_wide_12f", dates, csi, 50)
            liq_rows.append({
                "board": b_lbl, "min_amt": min_a,
                "n": st30["n_cand"], "med_amt": st30.get("med_amt_yi"),
                "s1_n": st30["s1_n"], "wr": st30.get("s1_wr"), "plr": st30.get("s1_plr"),
                "s1_20_23": st30.get("s1_mult_20_23"), "ex3_20_23": st30.get("s1_ex3_20_23"),
                "s1_21_23": st30.get("s1_mult_21_23"), "s1_50bps": st50.get("s1_mult_20_23"),
            })
    print(pd.DataFrame(liq_rows).to_string(index=False))

    # Update rounds_ledger.json
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 2]
    ledger["rounds"].append({
        "round": 2,
        "name": "True Monster Stratification + Entry Morphology + 10cm/20cm + Liquidity Floor (IS)",
        "morph_bare_pk": m_bare_rows,
        "morph_scored85_pk": morph_sc_rows,
        "tier_stratification": tier_rows,
        "board_10cm_vs_20cm": board_rows,
        "liquidity_floor_pk": liq_rows,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 2 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
