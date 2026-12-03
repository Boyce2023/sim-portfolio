#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Independent Adversarial Critic (Q8 Gate-2) for Wave 4A.

Audits all 6 Death Gates read-only against Wave 4A, Wave 2B, and raw market DBs:
  Gate 1: Causal timing, zero fwd_* leakage, S1 1-10d wait causal ablation, zero same-day swaps
  Gate 2: 2025-07-01 cash=1.0 independent VAULT reset + multi-anchor phase sensitivity
  Gate 3: Full return surge & drawdown drop (-60.02% -> -38.46%) attribution, ex3/ex5, 120 bps
  Gate 4: Raw a_daily / a_delisted_daily / Table 1 ST / suspension / limit-up-down verification
  Gate 5: P2 (303.10x) vs P3 (406.41x) cliff decomposition, all-4 & 1-by-1 ±2 sweeps, yearly stats
  Gate 6: verify_astock_rd_gate.py + independent 2024-12-31 physical truncation check

Zero yfinance (D12). Peak RSS < 1800 MB. Zero >= 50 MB retained caches.
"""
from __future__ import annotations

import argparse
import gc
import glob
import gzip
import json
import math
import pickle
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CRITIC_DIR = Path(__file__).resolve().parent
COEV_DIR = CRITIC_DIR.parent
W4_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"
SIM_DIR = COEV_DIR.parent.parent
TMP_DIR = CRITIC_DIR / "_tmp"

for _p in (str(W4_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table2_pit_bridge as t2b  # noqa: E402
import readout_s1_policy as rs1w  # noqa: E402
import readout_s3_mainwave as rs3w  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx, query_daily_t2_state  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _collect_term_cols(terms: list[dict[str, Any]]) -> set[str]:
    cols: set[str] = set()
    for t in terms:
        if t.get("kind") == "inter_mul":
            cols |= _collect_term_cols([t["a"], t["b"]])
        elif "col" in t:
            cols.add(str(t["col"]))
    return cols


def _needed_base_cols() -> set[str]:
    cols = {
        "date", "ticker", "j", "name", "sw2", "pol_sc", "r1", "amt20_yi",
        "buyable_next", "gap_pct", "orig_pass_gate",
        "sc_C_sector_leader", "sc_orig", "tie_orig", "score", "orig_sc",
        "stk_kpl_1d", "stk_kpl_5d", "s5a_strict", "d6_s5a_strict",
    }
    cols |= _collect_term_cols(rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"])
    cols |= _collect_term_cols(rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"])
    cols |= _collect_term_cols(rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"])
    return cols


def run_prep_t2() -> None:
    t0 = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    ctx = t2b.load_table2_context("2026-12-02")
    req_tickers: set[str] = set()
    base_keep = _needed_base_cols()

    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.concat([
            pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_isval.parquet"),
            pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_vault.parquet"),
        ], ignore_index=True)
        keep_c = [c for c in df.columns if (c in base_keep) or ("tag" in c.lower()) or ("t2_" in c) or (not c.startswith(("d1_", "d2_", "d3_", "d4_", "d5_", "d6_", "d7_", "d8_", "d9_", "d10_", "thm_", "t1o_")))]
        keep_c = [c for c in dict.fromkeys(keep_c) if not c.startswith("fwd_")]
        df = df[keep_c].copy()
        req_tickers.update(df["ticker"].astype(str).str[:6])
        out_df = t2b.attach_table2_features(df, ctx, t1_df=None)
        out_df.to_parquet(TMP_DIR / f"full_{fam.lower()}.parquet", index=False)
        del df, out_df
        gc.collect()

    slim_ctx = build_slim_daily_t2_ctx(ctx, keep_tickers=req_tickers)
    with gzip.open(TMP_DIR / "slim_t2_20261202.pkl.gz", "wb") as f:
        pickle.dump(slim_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    del ctx, slim_ctx
    gc.collect()
    print(f"[prep_t2] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def run_prep_t1() -> None:
    t0 = time.time()
    pairs_req: set[tuple[str, str]] = set()
    for fam in ("s1", "s2", "s3", "s4"):
        d = pd.read_parquet(TMP_DIR / f"full_{fam}.parquet", columns=["date", "ticker"])
        pairs_req.update(zip(d["date"].astype(str).str[:10], d["ticker"].astype(str).str[:6]))
    t1_df = t2b.load_table1_for_candidates(pairs_req, "2026-12-02").drop_duplicates(["date", "code6"], keep="first")
    for fam in ("s1", "s2", "s3", "s4"):
        p = TMP_DIR / f"full_{fam}.parquet"
        df = pd.read_parquet(p).drop(columns=[c for c in pd.read_parquet(p, columns=None).columns if c.startswith("t1_")], errors="ignore")
        df["_dt_k"] = df["date"].astype(str).str[:10]
        df["_c6_k"] = df["ticker"].astype(str).str[:6]
        res = df.merge(t1_df, left_on=["_dt_k", "_c6_k"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c in ("_dt_k", "_c6_k", "code6")]
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
        res.to_parquet(p, index=False)
        del df, res
        gc.collect()
    del t1_df
    gc.collect()
    print(f"[prep_t1] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def build_s1_queue_ablated(
    df: pd.DataFrame,
    hub: dict[str, Any],
    slim_ctx: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    sc_col: str,
    thr: float,
    wait_mode: str,
    wait_win: int,
    ablation: str,
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """
    ablation:
      - 'W4A_EXACT': exact replica of readout_s1_policy.build_s1_queue_with_wait
      - 'STRICT_FIRST_RES': stop waiting on VERY FIRST tw where ok_res fires (ignores tw+1 buyable_next!), plus filters tags
      - 'NO_TOXIC_BREAK': filters v3_tags before checking any(buyable_next) on break
    Also logs every S1 signal trace.
    """
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    dates = hub["dates"]
    ac = hub["ac_ff"]
    m_keep = np.isfinite(df[sc_col].to_numpy(np.float64)) & (df[sc_col].to_numpy(np.float64) >= float(thr))
    sub = df.loc[m_keep].sort_values(
        ["date", sc_col, "pol_sc", "r1", "amt20_yi", "j"],
        ascending=[True, False, False, False, False, True],
        kind="mergesort",
    )
    q: dict[int, list[dict[str, Any]]] = {}
    traces: list[dict[str, Any]] = []

    for ds, g in sub.groupby("date", sort=False):
        ts0 = d2i.get(str(ds), -1)
        if ts0 < 0 or ts0 >= T - 1:
            continue
        top5 = list(g.head(5).itertuples(index=False))
        step_logs = []
        chosen_tw = None
        for k in range(0, int(wait_win) + 1):
            tw = ts0 + k
            if tw >= T - 1:
                break
            tw_s = str(dates[tw])
            cands_tw: list[dict[str, Any]] = []
            for rk, r in enumerate(top5, 1):
                tk = str(r.ticker)
                c6 = tk[:6]
                m = t2m.get(tk, -1)
                if m < 0:
                    continue
                st = query_daily_t2_state(slim_ctx, tw_s, c6)
                if st is None:
                    continue
                if wait_mode == "Q1Q2_NOBRK":
                    ok_res = (st["qc"] in (1.0, 2.0)) and (st["brk"] < 0.5)
                elif wait_mode == "Q1Q2_OR_SP15":
                    ok_res = ((st["qc"] in (1.0, 2.0)) or (st["spiral"] >= 1.5)) and (st["brk"] < 0.5)
                else:
                    ok_res = True
                if not ok_res:
                    continue
                ent_t = tw + 1
                ok_px = bool(hub["ht"][ent_t, m] and hub["buyable_v3"][ent_t, m] and np.isfinite(hub["ao"][ent_t, m]) and hub["ao"][ent_t, m] > 0)
                pac_v = float(hub["pac"][ent_t, m])
                ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(ac[tw, m])
                if ok_px and np.isfinite(ref_px) and ref_px > 0:
                    gap = float(hub["ao"][ent_t, m]) / ref_px - 1.0
                    rv = float(ac[tw, m] / ac[tw - 20, m] - 1.0) if (tw >= 20 and np.isfinite(ac[tw, m]) and np.isfinite(ac[tw - 20, m]) and ac[tw - 20, m] > 0) else 0.0
                    gap_ok = not (gap > 0.08 or (rv > 0.0 and gap > 0.05))
                else:
                    gap, gap_ok = 0.0, False
                tagged = bool(tags.get((tw, m), False))
                cands_tw.append({
                    "m": int(m), "tk": tk, "name": str(r.name), "sw2": str(r.sw2),
                    "score": float(getattr(r, sc_col)), "rank": rk,
                    "buyable_next": bool(gap_ok), "gap_pct": round(gap * 100.0, 2),
                    "tagged": tagged, "qc": st["qc"], "spiral": st["spiral"], "brk": st["brk"],
                })
            if cands_tw:
                step_logs.append({
                    "k": k, "tw_date": tw_s, "n_res": len(cands_tw),
                    "n_buyable": sum(c["buyable_next"] for c in cands_tw),
                    "n_clean_buyable": sum((c["buyable_next"] and not c["tagged"]) for c in cands_tw),
                    "top1": f"{cands_tw[0]['tk']}({cands_tw[0]['name']}) qc={cands_tw[0]['qc']} sp={cands_tw[0]['spiral']:.2f} buy={cands_tw[0]['buyable_next']} tag={cands_tw[0]['tagged']}",
                })
            if ablation == "W4A_EXACT":
                stop = any(c["buyable_next"] for c in cands_tw)
            elif ablation == "NO_TOXIC_BREAK":
                stop = any((c["buyable_next"] and not c["tagged"]) for c in cands_tw)
            elif ablation == "STRICT_FIRST_RES":
                stop = any((not c["tagged"]) for c in cands_tw)
            else:
                raise ValueError(ablation)
            if stop:
                q.setdefault(int(tw), []).extend([
                    {k2: v2 for k2, v2 in c.items() if k2 in ("m", "score", "rank", "buyable_next", "gap_pct", "name", "sw2")}
                    for c in cands_tw
                ])
                chosen_tw = tw_s
                break
        traces.append({
            "sig_date": str(ds),
            "top1_cand": f"{top5[0].ticker}({top5[0].name}) sc={float(getattr(top5[0], sc_col)):.1f}",
            "chosen_res_date": chosen_tw,
            "res_steps": step_logs,
        })
    return q, traces


def _ex_top_k_mult(res: dict[str, Any], lo: str, hi: str, k_top: int) -> float:
    m_base = w3e.slice_7metrics(res, lo, hi)["mult"]
    tr = res["trades"]
    if tr.empty:
        return m_base
    sub = tr[(tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)]
    if sub.empty:
        return m_base
    sr = np.sort(sub["ret"].to_numpy(np.float64))
    mult = m_base
    for rt in sr[-min(k_top, len(sr)):]:
        if rt > 0:
            mult /= max(0.05, 1.0 + float(rt))
    return round(float(mult), 4)


def _calc_csi300_excess(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> float:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= eng.VAL_924_LO) & (dates <= eng.VAL_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0.0
    port_mult = float(np.prod(1.0 + res["daily_ret"][idx]))
    c300 = res["c300"]
    i_prev = max(0, int(idx[0]) - 1)
    c300_mult = float(c300[idx[-1]] / max(c300[i_prev], 1e-9)) if len(c300) else 1.0
    return round(((port_mult - 1.0) - (c300_mult - 1.0)) * 100.0, 2)


def _drawdown_window_info(res: dict[str, Any]) -> dict[str, Any]:
    dates = res["dates"]
    dr = res["daily_ret"]
    nav = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.insert(nav, 0, 1.0))[:-1]
    dd = nav / np.maximum(pk, 1e-12) - 1.0
    t_idx = int(np.argmin(dd))
    mdd = float(dd[t_idx]) * 100.0
    p_val = float(np.max(nav[: t_idx + 1])) if t_idx > 0 else 1.0
    p_idx = int(np.argmax(nav[: t_idx + 1])) if t_idx > 0 else 0
    tr = res["trades"]
    # Trades overlapping [p_date .. t_date]
    p_date, t_date = str(dates[p_idx]), str(dates[t_idx])
    sub = tr[(tr["exit_date"] >= p_date) & (tr["entry_date"] <= t_date)].copy() if not tr.empty else pd.DataFrame()
    losers = sub[sub["ret"] < 0].sort_values("ret").head(8) if not sub.empty else pd.DataFrame()
    return {
        "mdd_pct": round(mdd, 2),
        "peak_date": p_date,
        "trough_date": t_date,
        "peak_nav": round(float(nav[p_idx]), 4),
        "trough_nav": round(float(nav[t_idx]), 4),
        "top_losers_in_dd": [
            {
                "strat": str(r.strat), "code": str(r.code), "name": str(r.name),
                "entry": str(r.entry_date), "exit": str(r.exit_date),
                "ret_pct": float(r.ret_pct), "mae_low_pct": float(r.mae_low_pct),
            }
            for r in losers.itertuples(index=False)
        ] if not losers.empty else [],
    }


def run_gates_1_2_3_5() -> None:
    t0 = time.time()
    with gzip.open(TMP_DIR / "slim_t2_20261202.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(TMP_DIR / f"full_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)

    # Precompute scores
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig_v"] = pd.to_numeric(dfs["S1"]["sc_C_sector_leader"], errors="coerce")
    dfs["S2"]["sc_orig_v"] = pd.to_numeric(dfs["S2"]["sc_orig"], errors="coerce")
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S3"]["sc_orig_v"] = pd.to_numeric(dfs["S3"]["score"], errors="coerce")
    dfs["S3"]["sc_w4a_origlb"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("ORIG"), 1.0)
    dfs["S4"]["sc_orig_v"] = pd.to_numeric(dfs["S4"]["orig_sc"], errors="coerce")
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)

    q_m0 = {f: w2be.build_fam_queue(dfs[f], f, hub, "sc_orig_v", w2be.NATIVE_THR[f]) for f in ("S1", "S2", "S3", "S4")}
    q_s2_2b = w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", 91.0)
    q_s4_2b = w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", 118.0)
    q_s3_orig = q_m0["S3"]
    q_s3_origlb = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_w4a_origlb", 118.0)

    q_s1_wait_q12, tr_q12 = build_s1_queue_ablated(dfs["S1"], hub, slim_ctx, tags, "sc_orig_v", 125.0, "Q1Q2_NOBRK", 10, "W4A_EXACT")
    q_s1_wait_sp, tr_sp = build_s1_queue_ablated(dfs["S1"], hub, slim_ctx, tags, "sc_orig_v", 125.0, "Q1Q2_OR_SP15", 10, "W4A_EXACT")
    q_s1_wait_q12_strict, _ = build_s1_queue_ablated(dfs["S1"], hub, slim_ctx, tags, "sc_orig_v", 125.0, "Q1Q2_NOBRK", 10, "STRICT_FIRST_RES")
    q_s1_wait_sp_strict, _ = build_s1_queue_ablated(dfs["S1"], hub, slim_ctx, tags, "sc_orig_v", 125.0, "Q1Q2_OR_SP15", 10, "STRICT_FIRST_RES")
    q_s1_wait_q12_notox, _ = build_s1_queue_ablated(dfs["S1"], hub, slim_ctx, tags, "sc_orig_v", 125.0, "Q1Q2_NOBRK", 10, "NO_TOXIC_BREAK")
    q_s1_wait_sp_notox, _ = build_s1_queue_ablated(dfs["S1"], hub, slim_ctx, tags, "sc_orig_v", 125.0, "Q1Q2_OR_SP15", 10, "NO_TOXIC_BREAK")

    # Also assert W4A build_s1_queue_with_wait matches W4A_EXACT 100%
    q_w4a_q12 = rs1w.build_s1_queue_with_wait(dfs["S1"], hub, slim_ctx, "sc_orig_v", 125.0, None, "Q1Q2_NOBRK", 10)
    q_w4a_sp = rs1w.build_s1_queue_with_wait(dfs["S1"], hub, slim_ctx, "sc_orig_v", 125.0, None, "Q1Q2_OR_SP15", 10)
    assert set(q_w4a_q12.keys()) == set(q_s1_wait_q12.keys())
    assert set(q_w4a_sp.keys()) == set(q_s1_wait_sp.keys())

    thrs0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    models = {
        "A0_clean": (q_m0, 40),
        "A1_M3_clean": ({"S1": q_m0["S1"], "S2": q_s2_2b, "S3": q_s3_orig, "S4": q_s4_2b}, 40),
        "P1_S1_15d_Only": ({"S1": q_m0["S1"], "S2": q_s2_2b, "S3": q_s3_orig, "S4": q_s4_2b}, 15),
        "P2_S1_ResSp_15d": ({"S1": q_s1_wait_sp, "S2": q_s2_2b, "S3": q_s3_orig, "S4": q_s4_2b}, 15),
        "P2b_S1_ResQ12_15d": ({"S1": q_s1_wait_q12, "S2": q_s2_2b, "S3": q_s3_orig, "S4": q_s4_2b}, 15),
        "P3_S1_ResQ12_S3T2": ({"S1": q_s1_wait_q12, "S2": q_s2_2b, "S3": q_s3_origlb, "S4": q_s4_2b}, 15),
        "P3b_S1_ResSp_S3T2": ({"S1": q_s1_wait_sp, "S2": q_s2_2b, "S3": q_s3_origlb, "S4": q_s4_2b}, 15),
        "P2_STRICT_FIRST_RES": ({"S1": q_s1_wait_sp_strict, "S2": q_s2_2b, "S3": q_s3_orig, "S4": q_s4_2b}, 15),
        "P3_STRICT_FIRST_RES": ({"S1": q_s1_wait_q12_strict, "S2": q_s2_2b, "S3": q_s3_origlb, "S4": q_s4_2b}, 15),
        "P2_NO_TOXIC_BRK": ({"S1": q_s1_wait_sp_notox, "S2": q_s2_2b, "S3": q_s3_orig, "S4": q_s4_2b}, 15),
        "P3_NO_TOXIC_BRK": ({"S1": q_s1_wait_q12_notox, "S2": q_s2_2b, "S3": q_s3_origlb, "S4": q_s4_2b}, 15),
    }

    # --- GATE 1: Static grep for fwd_* + Full Run + Same-day Swap + Trade Parity + Wait Ablation ---
    fwd_cols = ["fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d", "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d"]
    fwd_hits = {}
    for py_p in sorted(W4_DIR.glob("*.py")):
        txt = py_p.read_text(encoding="utf-8", errors="ignore")
        hits = []
        for idx, ln in enumerate(txt.splitlines(), 1):
            for fc in fwd_cols:
                if fc in ln:
                    hits.append(f"L{idx}: {ln.strip()}")
        if hits:
            fwd_hits[py_p.name] = hits

    full_res: dict[str, dict[str, Any]] = {}
    gate1_out: dict[str, Any] = {"fwd_col_grep_hits": fwd_hits, "same_day_swaps": {}, "s1_wait_ablation": {}}
    gate3_out: dict[str, Any] = {"full_summary": {}, "dd_attribution": {}, "s1_trades": {}, "top5_trades": {}}

    w4a_best_csv = pd.read_csv(W4_DIR / "trades_best_clean.csv")

    for nm, (qq, h1) in models.items():
        hc = {"mode": "FIXED", "holds": {"S1": h1, "S2": 10, "S3": 10, "S4": 20}}
        r30 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        r120 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 120.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        full_res[nm] = r30
        tr = r30["trades"]

        # Same-day swap check: ent_t <= prev_ex_t OR entry_date <= prev_exit_date
        if len(tr) > 1:
            viol_idx = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum())
            viol_dt = int((tr["entry_date"].to_numpy()[1:] <= tr["exit_date"].to_numpy()[:-1]).sum())
        else:
            viol_idx, viol_dt = 0, 0
        gate1_out["same_day_swaps"][nm] = {"ent_le_prev_ex_t": viol_idx, "entry_le_prev_exit_date": viol_dt, "n_trades": int(len(tr))}

        m_f = w3e.slice_7metrics(r30, "2021-01-04", "2026-12-02")
        m_v = w3e.slice_7metrics(r30, "2025-07-01", "2026-12-02")
        m_120 = w3e.slice_7metrics(r120, "2021-01-04", "2026-12-02")
        mv_120 = w3e.slice_7metrics(r120, "2025-07-01", "2026-12-02")
        m_is = w3e.slice_7metrics(r30, "2021-01-04", "2023-12-31")
        m_vx = w3e.slice_7metrics(r30, "2024-01-01", "2025-06-30", exclude_924=True)
        m_vr = w3e.slice_7metrics(r30, "2024-01-01", "2025-06-30", exclude_924=False)

        gate3_out["full_summary"][nm] = {
            "mult_1202": m_f["mult"], "full_ex3": m_f["ex3_mult"], "full_ex5": _ex_top_k_mult(r30, "2021-01-04", "2026-12-02", 5),
            "full_mdd": m_f["mdd_pct"], "full_calmar": m_f["calmar"], "full_wr": m_f["wr_pct"], "full_n": m_f["n"],
            "is_mult": m_is["mult"], "val_ex924": m_vx["mult"], "val_raw": m_vr["mult"],
            "vault_cont": m_v["mult"], "vault_cont_ex3": m_v["ex3_mult"], "vault_cont_ex5": _ex_top_k_mult(r30, "2025-07-01", "2026-12-02", 5),
            "vault_cont_mdd": m_v["mdd_pct"], "vault_cont_n": m_v["n"],
            "mult_120bps": m_120["mult"], "full_120bps_ex3": m_120["ex3_mult"], "full_120bps_ex5": _ex_top_k_mult(r120, "2021-01-04", "2026-12-02", 5),
            "vault_120bps": mv_120["mult"],
            "csi300_ex_full": _calc_csi300_excess(r30, "2021-01-04", "2026-12-02"),
            "csi300_ex_vault": _calc_csi300_excess(r30, "2025-07-01", "2026-12-02"),
        }

        if nm in ("A0_clean", "A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P2b_S1_ResQ12_15d", "P3_S1_ResQ12_S3T2", "P3b_S1_ResSp_S3T2"):
            gate3_out["dd_attribution"][nm] = _drawdown_window_info(r30)
            s1t = tr[tr["strat"] == "S1"]
            gate3_out["s1_trades"][nm] = [
                {
                    "signal_date": str(r.signal_date), "entry_date": str(r.entry_date), "exit_date": str(r.exit_date),
                    "code": str(r.code), "name": str(r.name), "hold_days": int(r.hold_days), "ret_pct": float(r.ret_pct),
                }
                for r in s1t.itertuples(index=False)
            ]
            top5 = tr.sort_values("ret", ascending=False).head(5)
            gate3_out["top5_trades"][nm] = [
                {
                    "strat": str(r.strat), "entry": str(r.entry_date), "exit": str(r.exit_date),
                    "code": str(r.code), "name": str(r.name), "ret_pct": float(r.ret_pct),
                }
                for r in top5.itertuples(index=False)
            ]

    # Verify exact parity with trades_best_clean.csv
    p3_tr = full_res["P3_S1_ResQ12_S3T2"]["trades"]
    assert len(p3_tr) == len(w4a_best_csv), f"P3 trade count drift: {len(p3_tr)} vs {len(w4a_best_csv)}"
    max_ret_csv_diff = float(np.max(np.abs(p3_tr["ret"].to_numpy() - w4a_best_csv["ret"].to_numpy())))
    assert (p3_tr["code"].astype(str).to_numpy() == w4a_best_csv["code"].astype(str).str.zfill(6).to_numpy()).all()
    assert (p3_tr["entry_date"].astype(str).to_numpy() == w4a_best_csv["entry_date"].astype(str).to_numpy()).all()
    gate1_out["p3_csv_parity_max_ret_diff"] = max_ret_csv_diff

    # Save trade tables for Gate 4 raw DB verification (small CSVs < 50 KB)
    for key_csv in ("A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P2b_S1_ResQ12_15d", "P3_S1_ResQ12_S3T2"):
        full_res[key_csv]["trades"].to_csv(TMP_DIR / f"trades_{key_csv}.csv", index=False)

    # S1 Wait Causal Ablation comparison & full S1 signal trace
    gate1_out["s1_wait_ablation"] = {
        k: {
            "mult_1202": gate3_out["full_summary"][k]["mult_1202"],
            "vault_cont": gate3_out["full_summary"][k]["vault_cont"],
            "full_mdd": gate3_out["full_summary"][k]["full_mdd"],
        }
        for k in ("P2_S1_ResSp_15d", "P2_STRICT_FIRST_RES", "P2_NO_TOXIC_BRK", "P3_S1_ResQ12_S3T2", "P3_STRICT_FIRST_RES", "P3_NO_TOXIC_BRK")
    }
    gate1_out["s1_signal_traces_q12"] = tr_q12
    gate1_out["s1_signal_traces_sp"] = tr_sp

    # Match S1 signals back to original S1 pool dates (pub_date -> res_date -> entry_date)
    s1_orig_dates = sorted(dfs["S1"].loc[dfs["S1"]["sc_orig_v"] >= 125.0, "date"].astype(str).unique().tolist())
    # Map each res_date in tr_q12 and tr_sp to its pub_date(s)
    res_to_pub_q12 = {}
    for row in tr_q12:
        if row["chosen_res_date"]:
            res_to_pub_q12.setdefault(row["chosen_res_date"], []).append(row["sig_date"])
    res_to_pub_sp = {}
    for row in tr_sp:
        if row["chosen_res_date"]:
            res_to_pub_sp.setdefault(row["chosen_res_date"], []).append(row["sig_date"])
    for nm, rmap in [("P2_S1_ResSp_15d", res_to_pub_sp), ("P3_S1_ResQ12_S3T2", res_to_pub_q12)]:
        for item in gate3_out["s1_trades"][nm]:
            pubs = rmap.get(item["signal_date"], [])
            item["pub_signal_dates"] = pubs
            if pubs:
                i_pub = hub["d2i"].get(pubs[0], -1)
                i_res = hub["d2i"].get(item["signal_date"], -1)
                i_ent = hub["d2i"].get(item["entry_date"], -1)
                item["wait_days_k"] = (i_res - i_pub) if (i_pub >= 0 and i_res >= 0) else None
                item["res_to_entry_days"] = (i_ent - i_res) if (i_res >= 0 and i_ent >= 0) else None

    # --- GATE 3 EXTRA: Check what P1/P2/P3 held during A1_M3's drawdown window (peak -> trough) ---
    a1_dd = gate3_out["dd_attribution"]["A1_M3_clean"]
    pk_d, tr_d = a1_dd["peak_date"], a1_dd["trough_date"]
    dd_comp = {}
    for nm in ("A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P3_S1_ResQ12_S3T2"):
        r_m = full_res[nm]
        m_win = (r_m["dates"] >= pk_d) & (r_m["dates"] <= tr_d)
        win_mult = float(np.prod(1.0 + r_m["daily_ret"][m_win]))
        tr_sub = r_m["trades"]
        ov = tr_sub[(tr_sub["exit_date"] >= pk_d) & (tr_sub["entry_date"] <= tr_d)]
        dd_comp[nm] = {
            "window_mult": round(win_mult, 4),
            "window_ret_pct": round((win_mult - 1.0) * 100.0, 2),
            "trades_in_window": [
                {
                    "strat": str(r.strat), "code": str(r.code), "name": str(r.name),
                    "entry": str(r.entry_date), "exit": str(r.exit_date), "ret_pct": float(r.ret_pct),
                }
                for r in ov.itertuples(index=False)
            ],
        }
    gate3_out["a1_peak_trough_window_comparison"] = {"peak_date": pk_d, "trough_date": tr_d, "models": dd_comp}

    # --- GATE 2: 2025-07-01 Independent Cash=1.0 Reset VAULT + Multi-Anchor Sensitivity ---
    core5 = ["A0_clean", "A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P2b_S1_ResQ12_15d", "P3_S1_ResQ12_S3T2", "P3b_S1_ResSp_S3T2"]
    vault_reset_out: dict[str, Any] = {}
    for nm in core5:
        qq, h1 = models[nm]
        hc = {"mode": "FIXED", "holds": {"S1": h1, "S2": 10, "S3": 10, "S4": 20}}
        r30 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2025-07-01", "2026-12-02", 30.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        r120 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2025-07-01", "2026-12-02", 120.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        mv = w3e.slice_7metrics(r30, "2025-07-01", "2026-12-02")
        mv120 = w3e.slice_7metrics(r120, "2025-07-01", "2026-12-02")
        vault_reset_out[nm] = {
            "vault_reset_mult": mv["mult"],
            "vault_reset_ex3": mv["ex3_mult"],
            "vault_reset_ex5": _ex_top_k_mult(r30, "2025-07-01", "2026-12-02", 5),
            "vault_reset_mdd": mv["mdd_pct"],
            "vault_reset_calmar": mv["calmar"],
            "vault_reset_wr": mv["wr_pct"],
            "vault_reset_n": mv["n"],
            "vault_reset_120bps": mv120["mult"],
            "vault_reset_csi300_ex": _calc_csi300_excess(r30, "2025-07-01", "2026-12-02"),
            "first_3_trades": [
                {"strat": str(r.strat), "entry": str(r.entry_date), "exit": str(r.exit_date), "code": str(r.code), "name": str(r.name), "ret_pct": float(r.ret_pct)}
                for r in r30["trades"].head(3).itertuples(index=False)
            ],
        }

    # Multi-anchor reset dates
    anchor_dates = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]
    anchor_matrix: dict[str, dict[str, Any]] = {}
    for ad in anchor_dates:
        anchor_matrix[ad] = {}
        for nm in ("A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P3_S1_ResQ12_S3T2"):
            qq, h1 = models[nm]
            hc = {"mode": "FIXED", "holds": {"S1": h1, "S2": 10, "S3": 10, "S4": 20}}
            ra = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), ad, "2026-12-02", 30.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
            ma = w3e.slice_7metrics(ra, ad, "2026-12-02")
            mv_sub = w3e.slice_7metrics(ra, "2025-07-01", "2026-12-02")
            anchor_matrix[ad][nm] = {"from_anchor_mult": ma["mult"], "vault_sub_mult": mv_sub["mult"], "mdd_from_anchor": ma["mdd_pct"]}

    # --- GATE 5: 15-cell / 5-cell Plateau Audit (All-4 & S1+S3 & 1-by-1 Strategy Decomposition) ---
    def _eval_plateau(s1_mode: str, s1_h: int, s3_use_lb: bool, vary_fams: tuple[str, ...]) -> dict[str, Any]:
        grid = []
        hc_g = {"mode": "FIXED", "holds": {"S1": s1_h, "S2": 10, "S3": 10, "S4": 20}}
        wms = (0.8, 1.0, 1.2) if s3_use_lb else (1.0,)
        for wm in wms:
            if s3_use_lb:
                s3_sc = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("ORIG"), w_mult=wm)
            else:
                s3_sc = dfs["S3"]["sc_orig_v"].to_numpy()
            tmp3 = dfs["S3"].copy()
            tmp3["sc_e"] = s3_sc
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {
                    "S1": 125.0 + (off if "S1" in vary_fams else 0.0),
                    "S2": 91.0 + (off if "S2" in vary_fams else 0.0),
                    "S3": 118.0 + (off if "S3" in vary_fams else 0.0),
                    "S4": 118.0 + (off if "S4" in vary_fams else 0.0),
                }
                if s1_mode == "NONE":
                    qs1 = w2be.build_fam_queue(dfs["S1"], "S1", hub, "sc_orig_v", th_g["S1"])
                else:
                    qs1 = rs1w.build_s1_queue_with_wait(dfs["S1"], hub, slim_ctx, "sc_orig_v", th_g["S1"], None, s1_mode, 10)
                qg = {
                    "S1": qs1,
                    "S2": w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", th_g["S2"]),
                    "S3": w2be.build_fam_queue(tmp3, "S3", hub, "sc_e", th_g["S3"]),
                    "S4": w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", th_g["S4"]),
                }
                rg = run_strict_sim(hub, siphon, qg, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", th_g, hc_g, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
                rg_vlt = run_strict_sim(hub, siphon, qg, tags, None, ("S1", "S2", "S3", "S4"), "2025-07-01", "2026-12-02", 30.0, "fusion", th_g, hc_g, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
                grid.append({
                    "wm": wm, "off": off,
                    "full": w3e.slice_7metrics(rg, "2021-01-04", "2026-12-02")["mult"],
                    "mdd": w3e.slice_7metrics(rg, "2021-01-04", "2026-12-02")["mdd_pct"],
                    "is": w3e.slice_7metrics(rg, "2021-01-04", "2023-12-31")["mult"],
                    "val_ex": w3e.slice_7metrics(rg, "2024-01-01", "2025-06-30", exclude_924=True)["mult"],
                    "vault": w3e.slice_7metrics(rg, "2025-07-01", "2026-12-02")["mult"],
                    "vault_reset": w3e.slice_7metrics(rg_vlt, "2025-07-01", "2026-12-02")["mult"],
                })
        return {
            "n_cells": len(grid),
            "full_min": min(g["full"] for g in grid),
            "full_med": round(float(np.median([g["full"] for g in grid])), 4),
            "full_max": max(g["full"] for g in grid),
            "is_min": min(g["is"] for g in grid),
            "val_ex_min": min(g["val_ex"] for g in grid),
            "vault_min": min(g["vault"] for g in grid),
            "vault_reset_min": min(g["vault_reset"] for g in grid),
            "worst_mdd": min(g["mdd"] for g in grid),
            "grid": grid,
        }

    plateau_specs = [
        ("A1_M3", "NONE", 40, False),
        ("P1_H15", "NONE", 15, False),
        ("P2_WaitSp_S3Orig", "Q1Q2_OR_SP15", 15, False),
        ("P2b_WaitQ12_S3Orig", "Q1Q2_NOBRK", 15, False),
        ("P3_WaitQ12_S3OrigLB", "Q1Q2_NOBRK", 15, True),
        ("P3b_WaitSp_S3OrigLB", "Q1Q2_OR_SP15", 15, True),
    ]
    plateau_all4 = {}
    plateau_s13 = {}
    for lbl, s1m, s1h, s3lb in plateau_specs:
        plateau_all4[lbl] = _eval_plateau(s1m, s1h, s3lb, ("S1", "S2", "S3", "S4"))
        plateau_s13[lbl] = _eval_plateau(s1m, s1h, s3lb, ("S1", "S3"))

    # One-by-one strategy sensitivity at w_mult=1.0 for A1_M3, P2, P3
    one_by_one = {}
    for lbl, s1m, s1h, s3lb in [
        ("A1_M3", "NONE", 40, False),
        ("P2_WaitSp_S3Orig", "Q1Q2_OR_SP15", 15, False),
        ("P3_WaitQ12_S3OrigLB", "Q1Q2_NOBRK", 15, True),
    ]:
        one_by_one[lbl] = {}
        for fam in ("S1", "S2", "S3", "S4"):
            res_f = _eval_plateau(s1m, s1h, s3lb, (fam,))
            # Keep only w_mult=1.0 rows
            rows_10 = [g for g in res_f["grid"] if abs(g["wm"] - 1.0) < 1e-6]
            one_by_one[lbl][fam] = {
                "full_min": min(g["full"] for g in rows_10),
                "is_min": min(g["is"] for g in rows_10),
                "val_ex_min": min(g["val_ex"] for g in rows_10),
                "vault_reset_min": min(g["vault_reset"] for g in rows_10),
                "by_off": {str(g["off"]): {"full": g["full"], "is": g["is"], "val_ex": g["val_ex"], "vlt_rst": g["vault_reset"]} for g in rows_10},
            }

    # Yearly breakdown + 2024 ex924 for A1_M3, P1, P2, P2b, P3
    yearly_table = {}
    for nm in ("A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P2b_S1_ResQ12_15d", "P3_S1_ResQ12_S3T2"):
        r30 = full_res[nm]
        yrs = w3e.slice_yearly_all(r30)
        y24_ex = w3e.slice_7metrics(r30, "2024-01-01", "2024-12-31", exclude_924=True)
        yt = {}
        for y, info in yrs.items():
            yt[y] = {
                "mult": info["mult"],
                "mdd": info["mdd_pct"],
                "n": info["n"],
                "wr": info["wr_pct"],
                "csi300_ex": _calc_csi300_excess(r30, f"{y}-01-01", f"{y}-12-31"),
            }
        yt["2024_ex924"] = {
            "mult": y24_ex["mult"], "mdd": y24_ex["mdd_pct"], "n": y24_ex["n"],
            "csi300_ex": _calc_csi300_excess(r30, "2024-01-01", "2024-12-31", exclude_924=True),
        }
        yearly_table[nm] = yt

    # Save daily_ret <= 2024-12-31 for independent Gate 6 truncation check
    trunc_ref = {}
    for key_tr in ("P2_S1_ResSp_15d", "P3_S1_ResQ12_S3T2"):
        rm = full_res[key_tr]
        mtr = rm["dates"] <= "2024-12-31"
        trunc_ref[key_tr] = {"dates": rm["dates"][mtr].tolist(), "daily_ret": rm["daily_ret"][mtr].tolist()}
    with open(TMP_DIR / "trunc_ref.pkl", "wb") as f:
        pickle.dump(trunc_ref, f)

    payload = {
        "gate1": gate1_out,
        "gate2_vault_reset": vault_reset_out,
        "gate2_anchor_matrix": anchor_matrix,
        "gate3": gate3_out,
        "gate5_plateau_all4": plateau_all4,
        "gate5_plateau_s13": plateau_s13,
        "gate5_one_by_one": one_by_one,
        "gate5_yearly": yearly_table,
        "rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CRITIC_DIR / "_tmp_gates1235.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gates1235] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def run_gate4() -> None:
    t0 = time.time()
    DATA_DIR = SIM_DIR / "data"
    A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
    A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
    T1_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

    trade_sets = {}
    need_tickers: set[str] = set()
    need_codes: set[str] = set()
    need_dates: set[str] = set()

    for nm in ("A1_M3_clean", "P1_S1_15d_Only", "P2_S1_ResSp_15d", "P2b_S1_ResQ12_15d", "P3_S1_ResQ12_S3T2"):
        df_t = pd.read_csv(TMP_DIR / f"trades_{nm}.csv")
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        trade_sets[nm] = df_t
        need_tickers.update(df_t["ticker"].astype(str).tolist())
        need_codes.update(df_t["code"].astype(str).tolist())
        need_dates.update(df_t["signal_date"].astype(str).tolist())
        need_dates.update(df_t["entry_date"].astype(str).tolist())
        need_dates.update(df_t["exit_date"].astype(str).tolist())

    # 1) Read raw a_daily + a_delisted_daily directly for ONLY needed tickers <= 2026-12-02
    cols_px = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    raw_act = ds.dataset(A_DAILY_PQ).scanner(
        columns=cols_px,
        filter=ds.field("ticker").isin(sorted(need_tickers)) & (ds.field("date") <= pd.Timestamp("2026-12-02")),
    ).to_table().to_pandas()
    raw_act["dl"] = 0
    parts = [raw_act]
    if A_DELIST_PQ.exists():
        raw_del = ds.dataset(A_DELIST_PQ).scanner(
            columns=cols_px,
            filter=ds.field("ticker").isin(sorted(need_tickers)) & (ds.field("date") <= pd.Timestamp("2026-12-02")),
        ).to_table().to_pandas()
        if not raw_del.empty:
            raw_del["dl"] = 1
            parts.append(raw_del)
    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    # Compute adjusted open/close/high/low directly from raw close & adj_close!
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["scale"] = raw["adj_u"] / raw["close"]
    raw["adj_open"] = raw["open"] * raw["scale"]
    raw["adj_high"] = raw["high"] * raw["scale"]
    raw["adj_low"] = raw["low"] * raw["scale"]
    raw = raw.sort_values(["ticker", "dt"]).reset_index(drop=True)
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {
        (str(r.ticker), str(r.dt)): {
            "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
            "adj_open": float(r.adj_open), "adj_close": float(r.adj_u),
            "prev_adj_close": float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan,
            "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
        }
        for r in raw.itertuples(index=False)
    }
    del raw, raw_act, parts
    gc.collect()

    # 2) Read Table 1 PIT ST / Yizi / ZT / DT status directly for ONLY needed (date, code6)
    t1_cols = ["date", "code6", "name", "is_st", "is_zt", "is_yizi", "is_dt", "amt_yi"]
    t1 = ds.dataset(T1_PQ).scanner(
        columns=t1_cols,
        filter=ds.field("code6").isin(sorted(need_codes)) & ds.field("date").isin(sorted(need_dates)),
    ).to_table().to_pandas()
    t1_map = {
        (str(r.code6).zfill(6), str(r.date)[:10]): {
            "name": str(r.name), "is_st": bool(r.is_st),
            "is_zt": bool(r.is_zt), "is_yizi": bool(r.is_yizi), "is_dt": bool(r.is_dt),
        }
        for r in t1.itertuples(index=False)
    }
    del t1
    gc.collect()

    c_buy, c_sell = 0.00125, 0.00175
    gate4_out = {}
    for nm, df_t in trade_sets.items():
        max_px_in_err = 0.0
        max_px_ex_err = 0.0
        max_ret_err = 0.0
        st_sig_viol = 0
        st_ent_viol = 0
        susp_ent_viol = 0
        susp_ex_viol = 0
        yizi_buy_viol = 0
        dt_yizi_sell_viol = 0
        same_day_viol = 0
        bad_rows = []
        prev_ex_d = ""

        for idx, r in enumerate(df_t.itertuples(index=False)):
            tk = str(r.ticker)
            c6 = str(r.code).zfill(6)
            sd, ed, xd = str(r.signal_date), str(r.entry_date), str(r.exit_date)
            if prev_ex_d and ed <= prev_ex_d:
                same_day_viol += 1
            prev_ex_d = xd

            p_ent = px_map.get((tk, ed))
            p_ex = px_map.get((tk, xd))
            t1_sig = t1_map.get((c6, sd))
            t1_ent = t1_map.get((c6, ed))
            t1_ex = t1_map.get((c6, xd))

            if p_ent is None or p_ex is None or p_ent["volume"] <= 0 or p_ent["open"] <= 0:
                susp_ent_viol += 1
                bad_rows.append({"idx": idx, "issue": "SUSP_OR_MISSING_ENTRY", "tk": tk, "ed": ed})
                continue
            if p_ex["volume"] <= 0 or p_ex["open"] <= 0:
                susp_ex_viol += 1
                bad_rows.append({"idx": idx, "issue": "SUSP_EXIT", "tk": tk, "xd": xd})

            # Entry price check
            raw_in = p_ent["adj_open"]
            raw_ex = p_ex["adj_close"] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else p_ex["adj_open"]
            raw_ret = (raw_ex * (1.0 - c_sell)) / (raw_in * (1.0 + c_buy)) - 1.0

            e_in = abs(raw_in - float(r.entry_adj_px)) / max(raw_in, 1e-9)
            e_ex = abs(raw_ex - float(r.exit_adj_px)) / max(raw_ex, 1e-9)
            e_rt = abs(raw_ret - float(r.ret))
            max_px_in_err = max(max_px_in_err, e_in)
            max_px_ex_err = max(max_px_ex_err, e_ex)
            max_ret_err = max(max_ret_err, e_rt)
            if e_rt > 1e-5:
                bad_rows.append({"idx": idx, "issue": f"RET_ERR={e_rt:.2e}", "tk": tk, "ed": ed, "xd": xd, "sim_ret": float(r.ret), "raw_ret": raw_ret})

            # ST checks
            if t1_sig and t1_sig["is_st"]:
                st_sig_viol += 1
                bad_rows.append({"idx": idx, "issue": "ST_ON_SIG", "tk": tk, "sd": sd})
            if t1_ent and t1_ent["is_st"]:
                st_ent_viol += 1
                bad_rows.append({"idx": idx, "issue": "ST_ON_ENT", "tk": tk, "ed": ed})

            # One-word limit-up buy check (open == high == low and limit-up)
            is20 = c6.startswith(("30", "688", "689"))
            lim = 0.20 if is20 else 0.10
            pac_ent = p_ent["prev_adj_close"]
            if np.isfinite(pac_ent) and pac_ent > 0:
                op_r = p_ent["adj_open"] / pac_ent - 1.0
                if abs(p_ent["high"] - p_ent["low"]) <= 1e-4 and op_r >= lim - 0.005:
                    yizi_buy_viol += 1
                    bad_rows.append({"idx": idx, "issue": "YIZI_BUY", "tk": tk, "ed": ed})
            if t1_ent and t1_ent["is_yizi"]:
                yizi_buy_viol += 1
                bad_rows.append({"idx": idx, "issue": "T1_YIZI_BUY", "tk": tk, "ed": ed})

            # One-word limit-down forced sell check (at 09:25 open, not EOD)
            if str(r.exit_reason) != "HOLDING_OPEN_EOD":
                pac_ex = p_ex["prev_adj_close"]
                if np.isfinite(pac_ex) and pac_ex > 0:
                    ex_op_r = p_ex["adj_open"] / pac_ex - 1.0
                    if abs(p_ex["high"] - p_ex["low"]) <= 1e-4 and ex_op_r <= -(lim - 0.005):
                        dt_yizi_sell_viol += 1
                        bad_rows.append({"idx": idx, "issue": "YIZI_DT_SELL", "tk": tk, "xd": xd})

        gate4_out[nm] = {
            "n_trades": int(len(df_t)),
            "max_rel_px_in_err": float(max_px_in_err),
            "max_rel_px_ex_err": float(max_px_ex_err),
            "max_ret_err": float(max_ret_err),
            "st_sig_viol": st_sig_viol,
            "st_ent_viol": st_ent_viol,
            "susp_ent_viol": susp_ent_viol,
            "susp_ex_viol": susp_ex_viol,
            "yizi_buy_viol": yizi_buy_viol,
            "dt_yizi_sell_viol": dt_yizi_sell_viol,
            "same_day_viol": same_day_viol,
            "bad_rows": bad_rows,
        }

    # --- GATE 6 & CLEANUP moved to run_gate6() ---
    (CRITIC_DIR / "_tmp_gate4.json").write_text(json.dumps({"gate4_raw_db": gate4_out, "rss_mb": rss_mb(), "elapsed_sec": round(time.time() - t0, 2)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gate4] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def _unused_placeholder():
    (CRITIC_DIR / "_tmp_gate4.json").write_text(json.dumps({"gate4_raw_db": gate4_out, "rss_mb": rss_mb(), "elapsed_sec": round(time.time() - t0, 2)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gate4] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def run_gate6_prep() -> None:
    t0 = time.time()
    ctx_tr = t2b.load_table2_context("2024-12-31")
    slim_tr = build_slim_daily_t2_ctx(ctx_tr, keep_tickers=None)
    with gzip.open(TMP_DIR / "slim_t2_20241231.pkl.gz", "wb") as f:
        pickle.dump(slim_tr, f, protocol=pickle.HIGHEST_PROTOCOL)
    del slim_tr
    pairs_tr: set[tuple[str, str]] = set()
    for fam in ("S1", "S2", "S3", "S4"):
        d = pd.read_parquet(eng.W2B_DIR / "_cache" / f"trunc_{fam.lower()}_20241231.parquet")
        d = d[[c for c in d.columns if not c.startswith("fwd_")]].copy()
        pairs_tr.update(zip(d["date"].astype(str).str[:10], d["ticker"].astype(str).str[:6]))
        out_d = t2b.attach_table2_features(d, ctx_tr, t1_df=None)
        out_d.to_parquet(TMP_DIR / f"trunc_{fam.lower()}.parquet", index=False)
        del d, out_d
    del ctx_tr
    gc.collect()
    t1_tr = t2b.load_table1_for_candidates(pairs_tr, "2024-12-31").drop_duplicates(["date", "code6"], keep="first")
    for fam in ("s1", "s2", "s3", "s4"):
        p = TMP_DIR / f"trunc_{fam}.parquet"
        df = pd.read_parquet(p)
        df = df.drop(columns=[c for c in df.columns if c.startswith("t1_")], errors="ignore")
        df["_dt_k"] = df["date"].astype(str).str[:10]
        df["_c6_k"] = df["ticker"].astype(str).str[:6]
        res = df.merge(t1_tr, left_on=["_dt_k", "_c6_k"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c in ("_dt_k", "_c6_k", "code6")]
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
        res.to_parquet(p, index=False)
        del df, res
    del t1_tr
    gc.collect()
    print(f"[gate6_prep] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def run_gate6() -> None:
    t0 = time.time()
    trade_sets = {}
    for nm in ("P2_S1_ResSp_15d", "P3_S1_ResQ12_S3T2"):
        df_t = pd.read_csv(TMP_DIR / f"trades_{nm}.csv")
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        trade_sets[nm] = df_t
    with open(TMP_DIR / "trunc_ref.pkl", "rb") as f:
        trunc_ref = pickle.load(f)

    # --- GATE 6: Run verify_astock_rd_gate.py + Independent 2024-12-31 Truncation Check ---
    gate_cmd = [sys.executable, str(SIM_DIR / "scripts/verify_astock_rd_gate.py"), str(W4_DIR)]
    gp = subprocess.run(gate_cmd, capture_output=True, text=True)

    with gzip.open(TMP_DIR / "slim_t2_20241231.pkl.gz", "rb") as f:
        slim_tr = pickle.load(f)
    dfs_tr = {fam: pd.read_parquet(TMP_DIR / f"trunc_{fam.lower()}.parquet") for fam in ("S1", "S2", "S3", "S4")}
    hub_tr, siphon_tr = eng.load_w3b_hub_and_siphon("2024-12-31")
    tags_tr = eng.load_mapped_tags(hub_tr, dfs_tr)
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs_tr["S1"]["sc_orig_v"] = pd.to_numeric(dfs_tr["S1"]["sc_C_sector_leader"], errors="coerce")
    dfs_tr["S2"]["sc_2b"] = harn.score_from_terms(dfs_tr["S2"], "sc_orig", s2_t, 1.0)
    dfs_tr["S3"]["sc_orig_v"] = pd.to_numeric(dfs_tr["S3"]["score"], errors="coerce")
    dfs_tr["S3"]["sc_w4a_origlb"] = rs3w.apply_readout(dfs_tr["S3"], rs3w.get_locked_spec("ORIG"), 1.0)
    dfs_tr["S4"]["sc_2b"] = harn.score_from_terms(dfs_tr["S4"], "orig_sc", s4_t, 1.0)

    q_tr_s1_q12 = rs1w.build_s1_queue_with_wait(dfs_tr["S1"], hub_tr, slim_tr, "sc_orig_v", 125.0, "2024-12-31", "Q1Q2_NOBRK", 10)
    q_tr_s1_sp = rs1w.build_s1_queue_with_wait(dfs_tr["S1"], hub_tr, slim_tr, "sc_orig_v", 125.0, "2024-12-31", "Q1Q2_OR_SP15", 10)
    q_tr_s2 = w2be.build_fam_queue(dfs_tr["S2"], "S2", hub_tr, "sc_2b", 91.0, "2024-12-31")
    q_tr_s3_orig = w2be.build_fam_queue(dfs_tr["S3"], "S3", hub_tr, "sc_orig_v", 118.0, "2024-12-31")
    q_tr_s3_lb = w2be.build_fam_queue(dfs_tr["S3"], "S3", hub_tr, "sc_w4a_origlb", 118.0, "2024-12-31")
    q_tr_s4 = w2be.build_fam_queue(dfs_tr["S4"], "S4", hub_tr, "sc_2b", 118.0, "2024-12-31")
    thrs0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    hc15 = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}

    sim_tr_p2 = run_strict_sim(hub_tr, siphon_tr, {"S1": q_tr_s1_sp, "S2": q_tr_s2, "S3": q_tr_s3_orig, "S4": q_tr_s4}, tags_tr, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2024-12-31", 30.0, "fusion", thrs0, hc15, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
    sim_tr_p3 = run_strict_sim(hub_tr, siphon_tr, {"S1": q_tr_s1_q12, "S2": q_tr_s2, "S3": q_tr_s3_lb, "S4": q_tr_s4}, tags_tr, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2024-12-31", 30.0, "fusion", thrs0, hc15, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)

    # Compare daily_ret <= 2024-12-31 AND closed trades <= 2024-12-30
    assert list(sim_tr_p2["dates"]) == trunc_ref["P2_S1_ResSp_15d"]["dates"]
    assert list(sim_tr_p3["dates"]) == trunc_ref["P3_S1_ResQ12_S3T2"]["dates"]
    p2_dr_diff = float(np.max(np.abs(sim_tr_p2["daily_ret"] - np.asarray(trunc_ref["P2_S1_ResSp_15d"]["daily_ret"], dtype=np.float64))))
    p3_dr_diff = float(np.max(np.abs(sim_tr_p3["daily_ret"] - np.asarray(trunc_ref["P3_S1_ResQ12_S3T2"]["daily_ret"], dtype=np.float64))))

    tr_full_p2 = trade_sets["P2_S1_ResSp_15d"]
    tr_full_p3 = trade_sets["P3_S1_ResQ12_S3T2"]
    cmp_p2_full = tr_full_p2[tr_full_p2["exit_date"] <= "2024-12-30"]
    cmp_p2_tr = sim_tr_p2["trades"][sim_tr_p2["trades"]["exit_date"] <= "2024-12-30"]
    cmp_p3_full = tr_full_p3[tr_full_p3["exit_date"] <= "2024-12-30"]
    cmp_p3_tr = sim_tr_p3["trades"][sim_tr_p3["trades"]["exit_date"] <= "2024-12-30"]

    p2_trunc_diff = float(np.max(np.abs(cmp_p2_full["ret"].to_numpy() - cmp_p2_tr["ret"].to_numpy()))) if len(cmp_p2_full) == len(cmp_p2_tr) else 999.0
    p3_trunc_diff = float(np.max(np.abs(cmp_p3_full["ret"].to_numpy() - cmp_p3_tr["ret"].to_numpy()))) if len(cmp_p3_full) == len(cmp_p3_tr) else 999.0

    df_full_s3 = pd.read_parquet(TMP_DIR / "full_s3.parquet")
    df_full_s3 = df_full_s3[df_full_s3["date"].astype(str) <= "2024-12-31"].sort_values(["date", "ticker"]).reset_index(drop=True)
    df_tr_s3 = dfs_tr["S3"].sort_values(["date", "ticker"]).reset_index(drop=True)
    sc_full_s3 = rs3w.apply_readout(df_full_s3, rs3w.get_locked_spec("ORIG"), 1.0)
    sc_tr_s3 = df_tr_s3["sc_w4a_origlb"].to_numpy(np.float64)
    s3_sc_diff = float(np.max(np.abs(sc_full_s3 - sc_tr_s3))) if len(sc_full_s3) == len(sc_tr_s3) else 999.0

    gate6_out = {
        "verify_astock_rd_gate_exit": int(gp.returncode),
        "verify_astock_rd_gate_stdout": gp.stdout.strip(),
        "p2_trunc_daily_ret_diff": p2_dr_diff,
        "p3_trunc_daily_ret_diff": p3_dr_diff,
        "p2_trunc_trades_cmp_n": int(len(cmp_p2_tr)),
        "p2_trunc_max_ret_diff": p2_trunc_diff,
        "p3_trunc_trades_cmp_n": int(len(cmp_p3_tr)),
        "p3_trunc_max_ret_diff": p3_trunc_diff,
        "s3_origlb_trunc_score_diff": s3_sc_diff,
    }
    (CRITIC_DIR / "_tmp_gate6.json").write_text(json.dumps({"gate6_compliance_trunc": gate6_out, "rss_mb": rss_mb(), "elapsed_sec": round(time.time() - t0, 2)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gate6] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() < 1800.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "prep_t2", "prep_t1", "gates1235", "gate4", "gate6_prep", "gate6", "finalize_gate6"], default="all")
    args = ap.parse_args()
    if args.stage == "prep_t2":
        run_prep_t2()
    elif args.stage == "prep_t1":
        run_prep_t1()
    elif args.stage == "gates1235":
        run_gates_1_2_3_5()
    elif args.stage == "gate4":
        run_gate4()
    elif args.stage == "gate6_prep":
        run_gate6_prep()
    elif args.stage == "gate6":
        run_gate6()
    elif args.stage == "finalize_gate6":
        for st in ("gate6_prep", "gate6"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
        g1235 = json.loads((CRITIC_DIR / "_tmp_gates1235.json").read_text(encoding="utf-8"))
        g4 = json.loads((CRITIC_DIR / "_tmp_gate4.json").read_text(encoding="utf-8"))
        g6 = json.loads((CRITIC_DIR / "_tmp_gate6.json").read_text(encoding="utf-8"))
        merged = {**g1235, **g4, **g6}
        (CRITIC_DIR / "audit_raw_results.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR)
        for p in (CRITIC_DIR / "_tmp_gates1235.json", CRITIC_DIR / "_tmp_gate4.json", CRITIC_DIR / "_tmp_gate6.json"):
            if p.exists():
                p.unlink()
        print("[ALL AUDIT STAGES COMPLETE] audit_raw_results.json written cleanly.")
    else:
        for st in ("prep_t2", "prep_t1", "gates1235", "gate4", "gate6_prep", "gate6"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
        g1235 = json.loads((CRITIC_DIR / "_tmp_gates1235.json").read_text(encoding="utf-8"))
        g4 = json.loads((CRITIC_DIR / "_tmp_gate4.json").read_text(encoding="utf-8"))
        g6 = json.loads((CRITIC_DIR / "_tmp_gate6.json").read_text(encoding="utf-8"))
        merged = {**g1235, **g4, **g6}
        (CRITIC_DIR / "audit_raw_results.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR)
        for p in (CRITIC_DIR / "_tmp_gates1235.json", CRITIC_DIR / "_tmp_gate4.json", CRITIC_DIR / "_tmp_gate6.json"):
            if p.exists():
                p.unlink()
        print("[ALL AUDIT STAGES COMPLETE] audit_raw_results.json written cleanly.")


if __name__ == "__main__":
    main()
