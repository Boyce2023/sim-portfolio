#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_exit_and_redteam.py — Submodule 3 Master Runner:
1) Six asymmetric exit trees (E1..E6) PK across 3 baseline pools (A, B, AB) x (ALL_EW, TOP3_AMT, TOP3_GAP)
2) Empirical 1m/3s/5m microstructure slippage + 30..120 bps friction curve + 1Y/3Y/5Y capacity
3) Red-Team 4 Tortures: 11Y annual breakdown, +-20% neighborhood, ex3/ex924, V23.0 T+1 09:25 integration.
Output exclusively to: sim-portfolio/backtests_astock/rd_fangong2_t1_lowopen_20261202/exit_and_redteam/
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(HERE))

from exit_lib import build_derived_matrices, get_calendars, select_pool_candidates  # noqa: E402
from exit_trees import EXIT_NAMES, eval_event_series  # noqa: E402
from micro_audit import run_microstructure_audit  # noqa: E402
from redteam_v23 import (  # noqa: E402
    collect_events,
    load_v23_env,
    run_neighborhood_perturbation,
    run_yearly_breakdown,
    simulate_v23_with_exit_tree,
)


def _san(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 4)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return o


def main() -> None:
    t0 = time.time()
    print("[1/5] Loading _tmp_10y.pkl and building causal PIT matrices...")
    with open(PARENT / "_tmp_10y.pkl", "rb") as f:
        d = pickle.load(f)
    m_base = build_derived_matrices(d)
    cals = get_calendars(d)
    print(f"      Calendars: Cal_Strict={len(cals['Cal_Strict'])}d, Cal_MidWide={len(cals['Cal_MidWide'])}d ({time.time()-t0:.1f}s)")

    # Build pool_ab_pairs set (Cal_MidWide Pool AB) for 5m overlap check
    pool_ab_pairs: set[tuple[str, str]] = set()
    for _, ti in cals["Cal_MidWide"]:
        for j in select_pool_candidates(d, m_base, ti, "Pool_AB_Merge", "ALL_EW"):
            pool_ab_pairs.add((str(d["codes"][j]), str(d["dates"][ti + 1])))

    # TASK 1: 6 Exit Trees PK across 2 calendars x 3 pools x 3 selection modes
    print("[2/5] Task 1: Running 6 Exit Trees PK across Pools A / B / AB...")
    pools = ["Pool_A_ZT", "Pool_B_MidNoZT", "Pool_AB_Merge"]
    sels = ["ALL_EW", "TOP3_AMT", "TOP3_GAP"]
    exits_pk = ["E1_T2_Open", "E2_T2_Close", "E3_D1_TP8", "E3_D1_TP10", "E3_Pin_TP8", "E4_3to4_Tree", "E5_MA5_D5", "E5_MA5_D6", "E6_D3", "E6_D5", "E6_D6"]
    pk_results: dict[str, Any] = {}
    ev_cache: dict[tuple[str, str, str, str], pd.DataFrame] = {}

    for cname, evs in cals.items():
        pk_results[cname] = {}
        for pool in pools:
            pk_results[cname][pool] = {}
            for sel in sels:
                pk_results[cname][pool][sel] = {}
                for em in exits_pk:
                    df_ev = collect_events(d, m_base, evs, pool, sel, em)
                    ev_cache[(cname, pool, sel, em)] = df_ev
                    st_30 = eval_event_series(df_ev, d, rt_bps=30.0)
                    st_50 = eval_event_series(df_ev, d, rt_bps=50.0)
                    st_100 = eval_event_series(df_ev, d, rt_bps=100.0)
                    st_ex924_50 = eval_event_series(df_ev, d, rt_bps=50.0, ex924=True)
                    pk_results[cname][pool][sel][em] = {
                        "bps30": st_30,
                        "bps50": st_50,
                        "bps100": st_100,
                        "bps50_ex924": st_ex924_50,
                    }

    # TASK 2: Microstructure slippage & capacity curves
    print("[3/5] Task 2: Running 1m/3s/5m microstructure audit + friction/capacity curves...")
    micro_res = run_microstructure_audit(d, pool_ab_pairs)

    slip_tiers = [30, 50, 80, 100, 120]
    slip_curves: dict[str, Any] = {}
    key_combos = [
        ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E2_T2_Close"),
        ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E3_Pin_TP8"),
        ("Cal_Strict", "Pool_A_ZT", "TOP3_AMT", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_A_ZT", "TOP3_GAP", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_B_MidNoZT", "ALL_EW", "E2_T2_Close"),
        ("Cal_Strict", "Pool_B_MidNoZT", "ALL_EW", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E2_T2_Close"),
        ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E5_MA5_D6"),
        ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E6_D6"),
        ("Cal_Strict", "Pool_AB_Merge", "TOP3_AMT", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_AB_Merge", "TOP3_GAP", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_A_ZT", "ALL_EW", "E2_T2_Close"),
        ("Cal_MidWide", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_AB_Merge", "TOP3_AMT", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_AB_Merge", "TOP3_GAP", "E3_D1_TP8"),
    ]
    for cname, pool, sel, em in key_combos:
        df_ev = ev_cache[(cname, pool, sel, em)]
        k_lbl = f"{cname}|{pool}|{sel}|{em}"
        slip_curves[k_lbl] = {
            f"{b}bps": eval_event_series(df_ev, d, rt_bps=float(b)) for b in slip_tiers
        }
        slip_curves[k_lbl]["ex924_50bps"] = eval_event_series(df_ev, d, rt_bps=50.0, ex924=True)

    # Capacity thresholds (min_amt: 5e7, 1e8, 3e8, 5e8)
    cap_res: dict[str, Any] = {}
    for cname in ("Cal_Strict", "Cal_MidWide"):
        cap_res[cname] = {}
        for pool in ("Pool_A_ZT", "Pool_AB_Merge"):
            cap_res[cname][pool] = {}
            for amt_lbl, amt_v in [("50m", 5e7), ("1y_100m", 1e8), ("3y_300m", 3e8), ("5y_500m", 5e8)]:
                cap_res[cname][pool][amt_lbl] = {}
                for em in ("E2_T2_Close", "E3_D1_TP8", "E6_D6"):
                    df_c = collect_events(d, m_base, cals[cname], pool, "ALL_EW", em, min_amt=amt_v)
                    df_c3 = collect_events(d, m_base, cals[cname], pool, "TOP3_AMT", em, min_amt=amt_v)
                    cap_res[cname][pool][amt_lbl][em] = {
                        "ALL_EW_50bps": eval_event_series(df_c, d, rt_bps=50.0),
                        "TOP3_AMT_50bps": eval_event_series(df_c3, d, rt_bps=50.0),
                    }

    # TASK 3: Red-Team 4 Tortures
    print("[4/5] Task 3: Red-Team 4 Tortures (11Y yearly, +-20% perturb, ex3/ex924, V23 integration)...")
    yearly_res = {
        f"{c}|{p}|{s}|{e}": run_yearly_breakdown(ev_cache[(c, p, s, e)], d, rt_bps=50.0)
        for c, p, s, e in [
            ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8"),
            ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8"),
            ("Cal_Strict", "Pool_AB_Merge", "TOP3_AMT", "E3_D1_TP8"),
            ("Cal_Strict", "Pool_AB_Merge", "TOP3_GAP", "E3_D1_TP8"),
            ("Cal_MidWide", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8"),
            ("Cal_MidWide", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8"),
        ]
    }

    perturb_res = {
        "Cal_Strict|Pool_A|ALL_EW|E3_D1_TP8": run_neighborhood_perturbation(d, m_base, "Cal_Strict", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8", 50.0),
        "Cal_Strict|Pool_AB|ALL_EW|E3_D1_TP8": run_neighborhood_perturbation(d, m_base, "Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8", 50.0),
        "Cal_MidWide|Pool_AB|ALL_EW|E3_D1_TP8": run_neighborhood_perturbation(d, m_base, "Cal_MidWide", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8", 50.0),
    }

    ex3_res: dict[str, Any] = {}
    for c, p, s, e in [
        ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E2_T2_Close"),
        ("Cal_Strict", "Pool_A_ZT", "TOP3_AMT", "E2_T2_Close"),
        ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_A_ZT", "ALL_EW", "E3_Pin_TP8"),
        ("Cal_Strict", "Pool_A_ZT", "TOP3_AMT", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_B_MidNoZT", "ALL_EW", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E2_T2_Close"),
        ("Cal_Strict", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_AB_Merge", "TOP3_AMT", "E3_D1_TP8"),
        ("Cal_Strict", "Pool_AB_Merge", "TOP3_GAP", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_A_ZT", "ALL_EW", "E2_T2_Close"),
        ("Cal_MidWide", "Pool_A_ZT", "ALL_EW", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_AB_Merge", "ALL_EW", "E3_D1_TP8"),
        ("Cal_MidWide", "Pool_AB_Merge", "TOP3_AMT", "E3_D1_TP8"),
    ]:
        df_ev = ev_cache[(c, p, s, e)]
        ex3_res[f"{c}|{p}|{s}|{e}"] = {
            "base_50": eval_event_series(df_ev, d, rt_bps=50.0, ex3=False, ex924=False),
            "ex3_50": eval_event_series(df_ev, d, rt_bps=50.0, ex3=True, ex924=False),
            "ex924_50": eval_event_series(df_ev, d, rt_bps=50.0, ex3=False, ex924=True),
            "ex3_ex924_50": eval_event_series(df_ev, d, rt_bps=50.0, ex3=True, ex924=True),
            "ex3_80": eval_event_series(df_ev, d, rt_bps=80.0, ex3=True, ex924=False),
        }

    # Torture 4: V23.0 integration
    v23 = load_v23_env(d)
    # Self-check: empty picks reproduces V23 64.5147e
    v23_chk = simulate_v23_with_exit_tree(d, m_base, v23, {}, exit_mode="E2_T2_Close", rt_bps=30.0)
    v23_base_nav = v23_chk["windows"]["FULL_5Y"]["nav"]
    assert abs(v23_base_nav - 6451466704.8701) < 1.0, f"V23 check mismatch: {v23_base_nav}"

    v23_res: dict[str, Any] = {"v23_baseline_check_nav": v23_base_nav}
    dates = d["dates"]
    for cname in ("Cal_Strict", "Cal_MidWide"):
        for pool in ("Pool_A_ZT", "Pool_AB_Merge"):
            for sel in ("ALL_EW", "TOP3_AMT", "TOP3_GAP"):
                picks_t5: dict[int, list[int]] = {}
                for _, ti in cals[cname]:
                    ds_t1 = str(dates[ti + 1])
                    if ds_t1 not in v23["d2i5"]:
                        continue
                    js = select_pool_candidates(d, m_base, ti, pool, sel)
                    if len(js):
                        picks_t5[v23["d2i5"][ds_t1]] = [int(x) for x in js]
                for em in ("E1_T2_Open", "E2_T2_Close", "E3_D1_TP8", "E3_Pin_TP8", "E4_3to4_Tree", "E5_MA5_D6", "E6_D6"):
                    k_v = f"{cname}|{pool}|{sel}|{em}"
                    v23_res[k_v] = {}
                    for b in (30, 50, 80, 100):
                        v23_res[k_v][f"exact_{b}bps"] = simulate_v23_with_exit_tree(
                            d, m_base, v23, picks_t5, exit_mode=em, rt_bps=float(b),
                            preempt_mode="EXACT_TRIGGER", entry_mode="C_STRICT", preempt_extra_bps=20.0,
                        )
                    v23_res[k_v]["zero_conflict_50bps"] = simulate_v23_with_exit_tree(
                        d, m_base, v23, picks_t5, exit_mode=em, rt_bps=50.0,
                        preempt_mode="ZERO_CONFLICT", entry_mode="C_STRICT", preempt_extra_bps=0.0,
                    )

    summary = {
        "meta": {"elapsed_s": round(time.time() - t0, 1), "cal_strict_n": len(cals["Cal_Strict"]), "cal_midwide_n": len(cals["Cal_MidWide"])},
        "task1_exit_pk": pk_results,
        "task2_microstructure": micro_res,
        "task2_slippage_curves": slip_curves,
        "task2_capacity": cap_res,
        "task3_yearly": yearly_res,
        "task3_perturbation": perturb_res,
        "task3_ex3_ex924": ex3_res,
        "task3_v23_integration": v23_res,
    }
    (HERE / "summary.json").write_text(json.dumps(_san(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] Done! Wrote summary.json in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
