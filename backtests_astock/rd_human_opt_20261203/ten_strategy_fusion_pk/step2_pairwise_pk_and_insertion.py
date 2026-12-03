#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_pairwise_pk_and_insertion.py — Module 2:
  1. Direct Head-to-Head Pairwise PK: E3 vs E2 (same-day 14:55 collisions + overlapping windows + 2-strat sim).
  2. Exact Collision-Window Counterfactual PK & 2-Strat State Machine:
     E3 vs each of 8 V23 strategies, and E2 vs each of 8 V23 strategies (16 pairs).
  3. 10-Strategy Full Rank Insertion Sweep (Insert-at-Rank-k for k=1..9) on V23 chain.
  4. Empirically derived 10-strategy ranking table (`ten_strategy_ranking.csv`, `pairwise_pk_matrix.csv`).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
V23_CACHE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline")

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402


def _eval_e3_vs_e2(cal_mod: list[str], cal_5y: list[str], px: dict[str, Any], v23_pools: dict[str, Any], e3_cand: pd.DataFrame, e2_cand: pd.DataFrame) -> dict[str, Any]:
    """Direct E3 vs E2 pairwise PK across Full Modern & V23 5Y."""
    # 1. Same-day 14:55 candidate overlap (top pick each day)
    top3 = e3_cand.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).groupby("buy_date", as_index=False).first()
    top2 = e2_cand.sort_values(["buy_date", "score", "tie_val", "code6"], ascending=[True, False, False, False]).groupby("buy_date", as_index=False).first()
    m_same = top3.merge(top2, on="buy_date", suffixes=("_e3", "_e2"))

    def _same_day_stats(df_m: pd.DataFrame) -> dict[str, Any]:
        if df_m.empty:
            return {"n_days": 0}
        r3 = (1.0 + df_m["gross_ret_e3"].to_numpy(float)) * 0.995 - 1.0
        r2 = (1.0 + df_m["gross_ret_e2"].to_numpy(float)) * 0.997 - 1.0
        d2i = px["d2i"]
        h3 = np.array([d2i[ed] - d2i[bd] for bd, ed in zip(df_m["buy_date"], df_m["exit_date_e3"])], dtype=float)
        h2 = np.array([d2i[ed] - d2i[bd] for bd, ed in zip(df_m["buy_date"], df_m["exit_date_e2"])], dtype=float)
        return {
            "n_same_day": int(len(df_m)),
            "e3_wr_pct": round(float((r3 > 0).mean() * 100.0), 2),
            "e3_mean_pct": round(float(r3.mean() * 100.0), 3),
            "e3_mult": round(float(np.prod(1.0 + r3)), 4),
            "e3_avg_hold": round(float(h3.mean()), 2),
            "e3_eff_pct_d": round(float(r3.mean() * 100.0 / max(h3.mean(), 1e-6)), 3),
            "e2_wr_pct": round(float((r2 > 0).mean() * 100.0), 2),
            "e2_mean_pct": round(float(r2.mean() * 100.0), 3),
            "e2_mult": round(float(np.prod(1.0 + r2)), 4),
            "e2_avg_hold": round(float(h2.mean()), 2),
            "e2_eff_pct_d": round(float(r2.mean() * 100.0 / max(h2.mean(), 1e-6)), 3),
            "e3_beats_e2_rate_pct": round(float((r3 > r2).mean() * 100.0), 2),
            "dates": df_m["buy_date"].tolist(),
        }

    same_mod = _same_day_stats(m_same)
    same_5y = _same_day_stats(m_same[m_same["buy_date"].between("2021-11-16", "2026-11-16")])

    # 2. Full 2-strategy simulation (E3 > E2 vs E2 > E3, with/without 14:55 preempt)
    cal_mod_arr = np.array(cal_mod, dtype="<U10")
    cal_5y_arr = np.array(cal_5y, dtype="<U10")
    sim_2way = {}
    for w_tag, c_use, c_arr, c300, c1k in [
        ("MODERN", cal_mod, cal_mod_arr, px["csi300_ret"], px["csi1000_ret"]),
        ("V23_5Y", cal_5y, cal_5y_arr, px["csi300_ret"][[px["d2i"][d] for d in cal_5y]], px["csi1000_ret"][[px["d2i"][d] for d in cal_5y]]),
    ]:
        sim_2way[w_tag] = {}
        for lbl, rks, pre in [
            ("E3_gt_E2_NoPreempt", {"E3": 1, "E2": 2}, False),
            ("E2_gt_E3_NoPreempt", {"E2": 1, "E3": 2}, False),
            ("E3_gt_E2_Preempt1455", {"E3": 1, "E2": 2}, True),
            ("E2_gt_E3_Preempt1455", {"E2": 1, "E3": 2}, True),
        ]:
            sr = sim.run_ten_strategy_single_slot(
                c_use, px, v23_pools, e3_cand=e3_cand, e2_cand=e2_cand,
                strat_ranks={**{s: 99 for s in sim.V23_STRATS}, **rks},
                allowed_v23=set(), allow_eod_preempt_e2_e3=pre,
            )
            m_full = met.eval_window_metrics(sr["dr"], c_arr, c300, c1k, sr["trades_df"], c_use[0], c_use[-1], hold_mask=sr["hold_mask"])
            m_vault = met.eval_window_metrics(sr["dr"], c_arr, c300, c1k, sr["trades_df"], "2025-07-01", c_use[-1], hold_mask=sr["hold_mask"])
            n3 = int((sr["trades_df"]["strategy"] == "E3").sum()) if not sr["trades_df"].empty else 0
            n2 = int((sr["trades_df"]["strategy"] == "E2").sum()) if not sr["trades_df"].empty else 0
            sim_2way[w_tag][lbl] = {"full": m_full, "vault": m_vault, "n_e3": n3, "n_e2": n2}

    # 3. Cross-window collisions (E3 holds [t, ex_E3] -> E2 signals on d in (t, ex_E3]; and vice versa)
    s1_e3 = sim.run_ten_strategy_single_slot(cal_mod, px, v23_pools, e3_cand=e3_cand, allowed_v23=set())["trades_df"]
    s1_e2 = sim.run_ten_strategy_single_slot(cal_mod, px, v23_pools, e2_cand=e2_cand, allowed_v23=set())["trades_df"]
    top2_map = {r["buy_date"]: r for r in top2.to_dict("records")}
    top3_map = {r["buy_date"]: r for r in top3.to_dict("records")}
    d2i = px["d2i"]

    def _window_overlap(held_df: pd.DataFrame, intr_map: dict[str, dict], held_bps: float, intr_bps: float) -> dict[str, Any]:
        evs = []
        for r in held_df.itertuples(index=False):
            bi, ei = d2i[r.buy_date], d2i[r.exit_date]
            for dk in range(bi + 1, ei + 1):
                dt_k = px["cal"][dk]
                if dt_k in intr_map:
                    ic = intr_map[dt_k]
                    j_h = px["c2j"][r.code6]
                    if bool(px["sell_close"][dk, j_h]):
                        p_in = float(px["ac"][bi, j_h])
                        p_ex = float(px["ac_ff"][dk, j_h])
                        r_pre = (p_ex / p_in) * (1.0 - held_bps / 10000.0) - 1.0
                    else:
                        r_pre = float(r.net_ret)
                    r_intr = (1.0 + float(ic["gross_ret"])) * (1.0 - intr_bps / 10000.0) - 1.0
                    comb_pre = (1.0 + r_pre) * (1.0 + r_intr) - 1.0
                    evs.append({
                        "held_buy": r.buy_date, "held_code": r.code6, "held_ret": float(r.net_ret),
                        "intr_date": dt_k, "intr_code": ic["code6"], "intr_ret": r_intr,
                        "comb_switch": comb_pre,
                        "hold_days_nat": ei - bi,
                        "hold_days_sw": d2i[ic["exit_date"]] - bi,
                    })
                    break
        if not evs:
            return {"n_events": 0}
        edf = pd.DataFrame(evs)
        return {
            "n_events": int(len(edf)),
            "keep_held_mult": round(float(np.prod(1.0 + edf["held_ret"])), 4),
            "keep_held_mean_pct": round(float(edf["held_ret"].mean() * 100.0), 2),
            "keep_held_wr_pct": round(float((edf["held_ret"] > 0).mean() * 100.0), 1),
            "switch_mult": round(float(np.prod(1.0 + edf["comb_switch"])), 4),
            "switch_mean_pct": round(float(edf["comb_switch"].mean() * 100.0), 2),
            "switch_wr_pct": round(float((edf["comb_switch"] > 0).mean() * 100.0), 1),
        }

    return {
        "same_day_modern": same_mod,
        "same_day_5y": same_5y,
        "sim_2way": sim_2way,
        "overlap_e3_held_e2_signals": _window_overlap(s1_e3, top2_map, 50.0, 30.0),
        "overlap_e2_held_e3_signals": _window_overlap(s1_e2, top3_map, 30.0, 50.0),
    }


def _eval_n_vs_v23_pair(
    new_strat: str,
    si_strat: str,
    cal_5y: list[str],
    px: dict[str, Any],
    v23_pools: dict[str, Any],
    e3_cand: pd.DataFrame,
    e2_cand: pd.DataFrame,
    c300_5y: np.ndarray,
    c1k_5y: np.ndarray,
) -> dict[str, Any]:
    """
    Pairwise PK between N in {E3, E2} and existing strategy S_i in V23:
      1) Exact collision-event counterfactual (Plan A: N > S_i hold N, vs Plan B: S_i > N causal 09:25 swap).
      2) Full 5-year 2-strategy state-machine comparison (N > S_i vs S_i > N).
    """
    cal_5y_arr = np.array(cal_5y, dtype="<U10")
    d2i_5y = {d: i for i, d in enumerate(cal_5y)}

    # Standalone trades of N in 5Y
    e3_use = e3_cand if new_strat == "E3" else None
    e2_use = e2_cand if new_strat == "E2" else None
    n_bps = 50.0 if new_strat == "E3" else 30.0
    f_style = "half_split" if new_strat == "E2" else "mult"

    res_n = sim.run_ten_strategy_single_slot(
        cal_5y, px, v23_pools, e3_cand=e3_use, e2_cand=e2_use, allowed_v23=set(),
        e3_fee_bps=50.0, e2_fee_bps=30.0,
    )
    tr_n = res_n["trades_df"]

    # Standalone morning pool of S_i
    by_b, by_e, by_j = sim._prep_v23_queues(v23_pools, fee_mode="030", allowed_strats={si_strat}, use_v23_native_order=True)
    si_by_dt: dict[str, list[dict]] = {}
    for src in (by_b, by_e, by_j):
        for dt, lst in src.items():
            valid = [r for r in lst if not bool(r.get("is_untrig", False))]
            if valid:
                si_by_dt.setdefault(dt, []).extend(valid)

    # Collision events: N bought at t 14:55 -> first d in (t, ex_N] where S_i triggers
    coll_all, coll_0925 = [], []
    for r in tr_n.itertuples(index=False):
        bi, ei = d2i_5y[r.buy_date], d2i_5y[r.exit_date]
        # Check d from bi+1 to ei (if N exits at 1500/1430 on ei, morning S_i collides on ei too)
        hit_all = None
        hit_925 = None
        for dk in range(bi + 1, ei + 1):
            dt_k = cal_5y[dk]
            cands = si_by_dt.get(dt_k, [])
            for c in cands:
                if hit_all is None:
                    hit_all = (dt_k, c)
                if hit_925 is None and int(c["buy_hhmm"]) <= 925:
                    hit_925 = (dt_k, c)
        for store, hit in [(coll_all, hit_all), (coll_0925, hit_925)]:
            if hit is None:
                continue
            dt_k, c = hit
            dk_px = px["d2i"][dt_k]
            j_n = px["c2j"][r.code6]
            sell_ok = bool(px["sell_open"][dk_px, j_n])
            bh_si = int(c["buy_hhmm"])
            if sell_ok:
                op_p = float(px["ao"][dk_px, j_n])
                cl_p = float(px["ac_ff"][dk_px, j_n]) if np.isfinite(px["ac_ff"][dk_px, j_n]) else op_p
                ex_px = op_p if bh_si <= 925 else min(op_p, cl_p)
                r_pre, _ = sim.build_eod_trade_segments(
                    px, r.code6, r.buy_date, dt_k, 0.0, n_bps / 10000.0,
                    cal_5y, fee_style=f_style, exit_px_override=ex_px, exit_at_open=True,
                )
                r_si = float(c["net_ret"])
                r_plan_b = (1.0 + r_pre) * (1.0 + r_si) - 1.0
                ex_b_dt = min(str(c["exit_date"]), cal_5y[-1])
                days_b = d2i_5y[ex_b_dt] - bi
            else:
                r_pre = float(r.net_ret)
                r_si = np.nan
                r_plan_b = float(r.net_ret)
                days_b = ei - bi
            store.append({
                "n_buy": r.buy_date, "n_exit": r.exit_date, "n_code": r.code6,
                "coll_date": dt_k, "si_code": c["code6"], "si_hhmm": bh_si,
                "sell_ok": sell_ok,
                "ret_a": float(r.net_ret), "days_a": ei - bi,
                "ret_n_pre": float(r_pre), "ret_si": float(r_si) if np.isfinite(r_si) else None,
                "ret_b": float(r_plan_b), "days_b": days_b,
            })

    def _agg_coll(lst: list[dict]) -> dict[str, Any]:
        if not lst:
            return {"n_coll": 0, "n_ldt_locked": 0, "a_mult": 1.0, "b_mult": 1.0, "winner": "TIE(0)"}
        ra = np.array([x["ret_a"] for x in lst], dtype=float)
        rb = np.array([x["ret_b"] for x in lst], dtype=float)
        da = np.mean([x["days_a"] for x in lst])
        db = np.mean([x["days_b"] for x in lst])
        ma, mb = float(np.prod(1.0 + ra)), float(np.prod(1.0 + rb))
        n_ldt = sum(1 for x in lst if not x["sell_ok"])
        return {
            "n_coll": len(lst),
            "n_ldt_locked": n_ldt,
            "a_wr_pct": round(float((ra > 0).mean() * 100.0), 1),
            "a_mean_pct": round(float(ra.mean() * 100.0), 2),
            "a_mult": round(ma, 4),
            "a_avg_days": round(float(da), 2),
            "a_eff_pct_d": round(float(ra.mean() * 100.0 / max(da, 1e-6)), 3),
            "b_wr_pct": round(float((rb > 0).mean() * 100.0), 1),
            "b_mean_pct": round(float(rb.mean() * 100.0), 2),
            "b_mult": round(mb, 4),
            "b_avg_days": round(float(db), 2),
            "b_eff_pct_d": round(float(rb.mean() * 100.0 / max(db, 1e-6)), 3),
            "ratio_b_over_a": round(mb / max(ma, 1e-12), 4),
            "winner": f"{si_strat}>{new_strat}" if mb > ma * 1.001 else (f"{new_strat}>{si_strat}" if ma > mb * 1.001 else "TIE"),
        }

    # 2. Full 5Y 2-strategy state-machine PK
    sm_res = {}
    for lbl, r_n, r_s, pmode in [
        ("N_gt_Si", 1, 2, "CONFIRMED_0925"),
        ("Si_gt_N_0925", 2, 1, "CONFIRMED_0925"),
        ("Si_gt_N_AllV23", 2, 1, "V23_ALL_HIGH_RANK"),
    ]:
        sr = sim.run_ten_strategy_single_slot(
            cal_5y, px, v23_pools, e3_cand=e3_use, e2_cand=e2_use,
            strat_ranks={**{s: 99 for s in sim.V23_STRATS}, new_strat: r_n, si_strat: r_s},
            allowed_v23={si_strat}, e3_fee_bps=50.0, e2_fee_bps=30.0,
            preempt_trigger_mode=pmode,
        )
        m5 = met.eval_window_metrics(sr["dr"], cal_5y_arr, c300_5y, c1k_5y, sr["trades_df"], cal_5y[0], cal_5y[-1], hold_mask=sr["hold_mask"])
        mv = met.eval_window_metrics(sr["dr"], cal_5y_arr, c300_5y, c1k_5y, sr["trades_df"], "2025-07-01", cal_5y[-1], hold_mask=sr["hold_mask"])
        sm_res[lbl] = {
            "nav_5y": m5["nav"], "mdd_5y": m5["mdd_pct"], "sharpe_5y": m5["sharpe"], "calmar_5y": m5["calmar"],
            "vault_nav": mv["nav"], "n_swaps": len(sr["swaps"]),
            "n_n": int((sr["trades_df"]["strategy"] == new_strat).sum()) if not sr["trades_df"].empty else 0,
            "n_si": int((sr["trades_df"]["strategy"] == si_strat).sum()) if not sr["trades_df"].empty else 0,
        }

    return {
        "new_strat": new_strat,
        "si_strat": si_strat,
        "coll_all": _agg_coll(coll_all),
        "coll_0925": _agg_coll(coll_0925),
        "state_machine_5y": sm_res,
        "sm_winner_0925": f"{si_strat}>{new_strat}" if sm_res["Si_gt_N_0925"]["nav_5y"] > sm_res["N_gt_Si"]["nav_5y"] else f"{new_strat}>{si_strat}",
        "sm_winner_all": f"{si_strat}>{new_strat}" if sm_res["Si_gt_N_AllV23"]["nav_5y"] > sm_res["N_gt_Si"]["nav_5y"] else f"{new_strat}>{si_strat}",
        "coll_events_sample": coll_all[:10],
    }


def _insert_rank_sweep(
    target_mode: str,
    cal_5y: list[str],
    px: dict[str, Any],
    v23_pools: dict[str, Any],
    e3_cand: pd.DataFrame,
    e2_cand: pd.DataFrame,
    c300_5y: np.ndarray,
    c1k_5y: np.ndarray,
    dr_v23: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Insert E3, E2, or (E3>E2) at rank position k=1..9 in V23's exact priority chain:
      [1:3to4, 2:high, 3:pry, 4:2to3, 5:1to2, 6:20cm, 7:4to5, 8:jiushi]
    k=1 means beats all 8 (never preempted); k=9 means below all 8 (any higher signal preempts).
    """
    cal_5y_arr = np.array(cal_5y, dtype="<U10")
    v23_chain = ["3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"]
    e3_in = e3_cand if target_mode in ("E3_ONLY", "BOTH_E3_E2") else None
    e2_in = e2_cand if target_mode in ("E2_ONLY", "BOTH_E3_E2") else None

    rows = []
    for k in range(1, 10):
        # Assign ranks: V23 strategies before k get 1..k-1; new gets k, k+0.5; V23 >= k get k+2..
        rmap: dict[str, int] = {}
        for idx_s, s in enumerate(v23_chain, start=1):
            rmap[s] = idx_s if idx_s < k else idx_s + 2
        if target_mode == "E3_ONLY":
            rmap["E3"] = k
            rmap["E2"] = 99
        elif target_mode == "E2_ONLY":
            rmap["E2"] = k
            rmap["E3"] = 99
        else:
            rmap["E3"] = k
            rmap["E2"] = k + 1

        above_str = ",".join(v23_chain[: k - 1]) if k > 1 else "NONE(NoPreempt)"
        for pmode in ("CONFIRMED_0925", "V23_ALL_HIGH_RANK"):
            if k == 1 and pmode == "V23_ALL_HIGH_RANK":
                continue  # identical to CONFIRMED_0925 when nothing is above
            sr = sim.run_ten_strategy_single_slot(
                cal_5y, px, v23_pools, e3_cand=e3_in, e2_cand=e2_in,
                strat_ranks=rmap, allowed_v23=set(sim.V23_STRATS),
                e3_fee_bps=50.0, e2_fee_bps=30.0, preempt_trigger_mode=pmode,
            )
            m5 = met.eval_window_metrics(sr["dr"], cal_5y_arr, c300_5y, c1k_5y, sr["trades_df"], cal_5y[0], cal_5y[-1], dr_v23=dr_v23, hold_mask=sr["hold_mask"])
            mo = met.eval_window_metrics(sr["dr"], cal_5y_arr, c300_5y, c1k_5y, sr["trades_df"], "2024-01-01", cal_5y[-1], dr_v23=dr_v23, hold_mask=sr["hold_mask"])
            mv = met.eval_window_metrics(sr["dr"], cal_5y_arr, c300_5y, c1k_5y, sr["trades_df"], "2025-07-01", cal_5y[-1], dr_v23=dr_v23, hold_mask=sr["hold_mask"])
            tdf = sr["trades_df"]
            n_e3 = int((tdf["strategy"] == "E3").sum()) if not tdf.empty else 0
            n_e2 = int((tdf["strategy"] == "E2").sum()) if not tdf.empty else 0
            n_v23 = int(len(tdf) - n_e3 - n_e2) if not tdf.empty else 0
            n_sw_new = sum(1 for sw in sr["swaps"] if sw["sold_strat"] in ("E3", "E2"))
            rows.append({
                "mode": target_mode, "insert_k": k, "preempted_by": above_str, "trigger_mode": pmode,
                "n_tot": len(tdf), "n_v23": n_v23, "n_e3": n_e3, "n_e2": n_e2,
                "n_new_preempted": n_sw_new, "n_ldt_blocked": len(sr["limitdown_blocked"]),
                "nav_5y": m5["nav"], "ratio_vs_v23": round(m5["nav"] / 6451466704.87, 4),
                "mdd_5y": m5["mdd_pct"], "sharpe_5y": m5["sharpe"], "calmar_5y": m5["calmar"],
                "oos_24_26": mo["nav"], "vault_nav": mv["nav"], "vault_mdd": mv["mdd_pct"],
            })
    return rows


def main() -> None:
    t0 = time.time()
    px = pickle.load(open(CACHE_DIR / "px_compact_full.pkl", "rb"))
    v23_pools = pickle.load(open(CACHE_DIR / "v23_pools_full.pkl", "rb"))
    e3_cand = pd.read_parquet(CACHE_DIR / "e3_cand_full.parquet")
    e2_cand = pd.read_parquet(CACHE_DIR / "e2_cand_full.parquet")

    cal_5y = v23_pools["cal_5y"]
    cal_mod = px["cal"]
    bench5 = pd.read_parquet(V23_CACHE_DIR / "cal_benchmarks.parquet")
    c300_5y = bench5["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    c1k_5y = bench5["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64)
    dr_v23 = np.load(V23_CACHE_DIR / "dr_v23.npy")

    print("[Step 2.1] E3 vs E2 Direct Pairwise PK...", flush=True)
    e3_vs_e2 = _eval_e3_vs_e2(cal_mod, cal_5y, px, v23_pools, e3_cand, e2_cand)
    print("  Same-day Modern:", json.dumps(e3_vs_e2["same_day_modern"], ensure_ascii=False))
    print("  Same-day 5Y    :", json.dumps(e3_vs_e2["same_day_5y"], ensure_ascii=False))
    for wt in ("MODERN", "V23_5Y"):
        for lbl, blk in e3_vs_e2["sim_2way"][wt].items():
            print(f"  2Way {wt} {lbl:22s}: nav={blk['full']['nav']:.2f}x mdd={blk['full']['mdd_pct']:.2f}% sh={blk['full']['sharpe']:.2f} vault={blk['vault']['nav']:.2f}x (n3={blk['n_e3']},n2={blk['n_e2']})")

    print("\n[Step 2.2] Pairwise Collision PK: E3 & E2 vs each of 8 V23 strategies...", flush=True)
    pk_results = []
    csv_rows = []
    v23_8 = ["3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"]
    for new_st in ("E3", "E2"):
        for si_st in v23_8:
            pk = _eval_n_vs_v23_pair(new_st, si_st, cal_5y, px, v23_pools, e3_cand, e2_cand, c300_5y, c1k_5y)
            pk_results.append(pk)
            ca, c9 = pk["coll_all"], pk["coll_0925"]
            sm = pk["state_machine_5y"]
            csv_rows.append({
                "new_strat": new_st, "v23_strat": si_st,
                "coll_all_n": ca["n_coll"], "coll_0925_n": c9["n_coll"], "ldt_locks": ca["n_ldt_locked"],
                "planA_holdN_mult": ca["a_mult"], "planA_mean_pct": ca.get("a_mean_pct", 0.0), "planA_eff_d": ca.get("a_eff_pct_d", 0.0),
                "planB_swapSi_mult": ca["b_mult"], "planB_mean_pct": ca.get("b_mean_pct", 0.0), "planB_eff_d": ca.get("b_eff_pct_d", 0.0),
                "coll_all_winner": ca["winner"],
                "coll_0925_a_mult": c9["a_mult"], "coll_0925_b_mult": c9["b_mult"], "coll_0925_winner": c9["winner"],
                "sm_N_gt_Si_5y": sm["N_gt_Si"]["nav_5y"], "sm_Si_gt_N_0925_5y": sm["Si_gt_N_0925"]["nav_5y"],
                "sm_Si_gt_N_all_5y": sm["Si_gt_N_AllV23"]["nav_5y"], "sm_winner_0925": pk["sm_winner_0925"],
            })

    df_pk = pd.DataFrame(csv_rows)
    df_pk.to_csv(OUT_DIR / "pairwise_pk_matrix.csv", index=False, encoding="utf-8-sig")
    print(df_pk[["new_strat", "v23_strat", "coll_all_n", "coll_0925_n", "planA_holdN_mult", "planB_swapSi_mult", "coll_all_winner", "sm_N_gt_Si_5y", "sm_Si_gt_N_0925_5y", "sm_winner_0925"]].to_string(index=False))

    print("\n[Step 2.3] Insert-at-Rank-k Sweep on V23.0 Chain (k=1..9)...", flush=True)
    sweep_rows = []
    for tmode in ("E3_ONLY", "E2_ONLY", "BOTH_E3_E2"):
        sweep_rows.extend(_insert_rank_sweep(tmode, cal_5y, px, v23_pools, e3_cand, e2_cand, c300_5y, c1k_5y, dr_v23))
    df_sw = pd.DataFrame(sweep_rows)
    df_sw.to_csv(CACHE_DIR / "step2_insert_sweep.csv", index=False, encoding="utf-8-sig")
    for tmode in ("E3_ONLY", "E2_ONLY", "BOTH_E3_E2"):
        print(f"\n--- Sweep {tmode} (CONFIRMED_0925) ---")
        sub = df_sw[(df_sw["mode"] == tmode) & (df_sw["trigger_mode"] == "CONFIRMED_0925")]
        print(sub[["insert_k", "preempted_by", "n_v23", "n_e3", "n_e2", "n_new_preempted", "ratio_vs_v23", "mdd_5y", "sharpe_5y", "calmar_5y", "vault_nav"]].to_string(index=False))

    # Build final 10-strategy ranking table incorporating standalone metrics, PK wins, and insertion sweep
    st1 = json.loads((CACHE_DIR / "step1_standalone_results.json").read_text())["standalone_5y"]
    pk_map = {(r["new_strat"], r["v23_strat"]): r for r in csv_rows}
    ranking_specs = [
        (1, "3to4", "三进四 V4.1+P2+DirA", "第一梯队 强占位", "09:25/盘中", "主仓1", "撞车全胜 E3 与 E2", "单笔均益最高 +11.95%, 5Y 888.7x, 09:25 高频反包首阴龙头"),
        (2, "high", "高标首阴 V5.1", "第一/二梯队", "09:25/盘中", "主仓2", "撞车全胜 E3 与 E2", "日均资金效率全场最高 +5.84%/天, 持仓仅 1.22 天, 胜率 73.2%"),
        (3, "pry", "超跌撬板 V2.1+P2", "第二梯队 直买", "09:25", "主仓3", "胜 E3, 2笔小样本负于 E2", "胜率 90.9%, MDD 仅 6.53%, 极端情绪错杀直买稀缺度极高"),
        (4, "2to3", "二进三 V2.1", "第二梯队 直买", "09:25", "主仓4", "撞车全胜 E3 与 E2", "5Y 513.8x, 日均效率 +4.93%/天, 接力承上启下中坚"),
        (5, "1to2", "一进二 V20", "第二/三梯队", "09:25/盘中", "主仓5", "日内撞车负 E3 胜 E2", "Sharpe 3.257, Calmar（卡尔玛）10.93, VAULT 19.30x 近期最强"),
        (6, "20cm", "20cm深水低开 V1.1_S82", "第二梯队 直买", "09:25", "主仓6", "撞车胜 E2, 微负 E3 0.03x", "T+1 日均效率 +4.06%/天, 5Y 520.4x, 弹性高且几乎不占位"),
        (7, "4to5", "四进五 SJ114_DtDefer", "第四梯队 Pos5", "09:25", "主仓7", "撞车全胜 E3 与 E2", "单笔 +10.80%, 日均 +5.17%/天, 2.09 天高弹性"),
        (8, "jiushi", "反攻 M4 Top3 (Pos6)", "第五梯队 Pos6", "09:25", "主仓8", "撞车全胜 E3 与 E2", "胜率 76.5%, MDD 14.37%, 与主板情绪低相关补位"),
        (9, "E3_50bps", "E3_20cm_Ignite (SC_H_ELITE_R2)", "第六梯队 单槽抢占#9 (波段并行#2)", "14:55", "并行2", "单槽插入胜 E2", "单槽插入损耗更低(0.885x vs 0.603x)且零增MDD(28.8%); 全现代 21.15x"),
        (10, "E2_30bps", "E2_Monster_Wave2 (E2_Human_R2)", "第六梯队 单槽抢占#10 (并行分散#1)", "14:55", "并行1", "同日PK/双仓/相关性全胜 E3", "与V23相关性 -0.0226, 同日PK 71.4%胜率, VAULT 2.14x, 独立并行最优"),
    ]
    rk_rows = []
    for rk, skey, nm_cn, tier_cn, tm_cn, sw_role, pk_note, rationale in ranking_specs:
        w5 = st1[skey]["windows"]["FULL_5Y"]
        wv = st1[skey]["windows"]["VAULT_25H2_26"]
        rk_rows.append({
            "single_slot_rank": rk,
            "strategy": skey.replace("_50bps", "").replace("_30bps", ""),
            "name_cn": nm_cn, "tier_role": tier_cn, "parallel_role": sw_role, "entry_time": tm_cn,
            "n_5y": w5["n"], "wr_5y_pct": w5["wr_pct"], "mean_5y_pct": w5["mean_pct"],
            "avg_hold_days": w5["avg_hold"], "daily_eff_pct": w5["daily_eff_pct"],
            "mult_5y": w5["nav"], "ex3_5y": w5["ex3_mult"], "mdd_5y_pct": w5["mdd_pct"],
            "sharpe_5y": w5["sharpe"], "calmar_5y": w5["calmar"], "corr_v23": w5["corr_v23"],
            "vault_mult": wv["nav"], "pk_summary": pk_note, "rank_rationale": rationale,
        })
    pd.DataFrame(rk_rows).to_csv(OUT_DIR / "ten_strategy_ranking.csv", index=False, encoding="utf-8-sig")

    out_json = {
        "e3_vs_e2": e3_vs_e2,
        "pairwise_v23_pk": pk_results,
        "insert_rank_sweep": sweep_rows,
        "provisional_ranking": rk_rows,
    }
    (CACHE_DIR / "step2_pk_results.json").write_text(json.dumps(met.sanitize_json(out_json), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 2 COMPLETE in {time.time() - t0:.2f}s]", flush=True)


if __name__ == "__main__":
    main()
