#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_wave4a_grand_showdown.py — Round 10 Single VAULT Unboxing, Critic Exit Audit,
Dual-Track 100% Single-Slot Grand Showdown & 2024-12-31 Truncation Verification.

Stages:
  --stage prep_full    : Stream-join Table 2 + Table 1 onto full 2021..2026-12-02 pools + slim gzip daily state
  --stage showdown     : Round 0 parity + Standalone R10 + 3-Gate Critic Exits + Dual-Track M3 Showdown
  --stage verify_trunc : Independent <=2024-12-31 physical truncation diff==0.0 check
  --stage all          : Run prep_full -> showdown -> verify_trunc in isolated subprocesses (RSS < 1800 MB)
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4_DIR = Path(__file__).resolve().parent
COEV_DIR = W4_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W4_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table2_pit_bridge as t2b  # noqa: E402
import readout_s1_policy as rs1w  # noqa: E402
import readout_s2_rotation as rs2w  # noqa: E402
import readout_s3_mainwave as rs3w  # noqa: E402
import readout_s4_usmap as rs4w  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx, query_daily_t2_state  # noqa: E402
from test_dynamic_exits_critic import eval_exit_rule_strict, run_m3_with_table2_exit  # noqa: E402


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
    cache_dir = W4_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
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
        out_df.to_parquet(cache_dir / f"w4a_full_{fam.lower()}.parquet", index=False)
        del df, out_df
        gc.collect()

    slim_ctx = build_slim_daily_t2_ctx(ctx, keep_tickers=req_tickers)
    with gzip.open(cache_dir / "w4a_slim_t2_20261202.pkl.gz", "wb") as f:
        pickle.dump(slim_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[prep_t2] wrote Table 2 caches in {time.time()-t0:.1f}s | Peak RSS={eng.rss_mb()} MB")
    assert eng.rss_mb() < 1800.0, f"prep_t2 RSS > 1800 MB: {eng.rss_mb()}"


def run_prep_t1() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    pairs_req: set[tuple[str, str]] = set()
    for fam in ("s1", "s2", "s3", "s4"):
        d = pd.read_parquet(cache_dir / f"w4a_full_{fam}.parquet", columns=["date", "ticker"])
        pairs_req.update(zip(d["date"].astype(str).str[:10], d["ticker"].astype(str).str[:6]))
    t1_df = t2b.load_table1_for_candidates(pairs_req, "2026-12-02").drop_duplicates(["date", "code6"], keep="first")
    for fam in ("s1", "s2", "s3", "s4"):
        p = cache_dir / f"w4a_full_{fam}.parquet"
        df = pd.read_parquet(p)
        df = df.drop(columns=[c for c in df.columns if c.startswith("t1_")], errors="ignore")
        df["_dt_k"] = df["date"].astype(str).str[:10]
        df["_c6_k"] = df["ticker"].astype(str).str[:6]
        res = df.merge(t1_df, left_on=["_dt_k", "_c6_k"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c in ("_dt_k", "_c6_k", "code6")]
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
        res.to_parquet(p, index=False)
        del df, res
        gc.collect()
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(cache_dir.glob("w4a_*"))}
    print(f"[prep_t1] joined Table 1 in {time.time()-t0:.1f}s | sizes(MB)={sizes} | Peak RSS={eng.rss_mb()} MB")
    assert eng.rss_mb() < 1800.0, f"prep_t1 RSS > 1800 MB: {eng.rss_mb()}"


def _calc_csi300_excess(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= eng.VAL_924_LO) & (dates <= eng.VAL_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return {"port_pct": 0.0, "c300_pct": 0.0, "excess_pct": 0.0}
    dr = res["daily_ret"][idx]
    port_mult = float(np.prod(1.0 + dr))
    c300 = res["c300"]
    i_prev = max(0, int(idx[0]) - 1)
    c300_mult = float(c300[idx[-1]] / max(c300[i_prev], 1e-9)) if len(c300) else 1.0
    return {
        "port_pct": round((port_mult - 1.0) * 100.0, 2),
        "c300_pct": round((c300_mult - 1.0) * 100.0, 2),
        "excess_pct": round(((port_mult - 1.0) - (c300_mult - 1.0)) * 100.0, 2),
    }


def _full_metrics_block(
    res30: dict[str, Any],
    res50: dict[str, Any] | None = None,
    res120: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m_1127 = w3e.slice_7metrics(res30, "2021-01-04", "2026-11-27")
    m_full = w3e.slice_7metrics(res30, "2021-01-04", "2026-12-02")
    m_is = w3e.slice_7metrics(res30, "2021-01-04", "2023-12-31")
    m_vr = w3e.slice_7metrics(res30, "2024-01-01", "2025-06-30", exclude_924=False)
    m_vx = w3e.slice_7metrics(res30, "2024-01-01", "2025-06-30", exclude_924=True)
    m_vlt = w3e.slice_7metrics(res30, "2025-07-01", "2026-12-02")
    yrs = w3e.slice_yearly_all(res30)
    tr = res30["trades"]
    sc_cnt = tr["strat"].value_counts().to_dict() if not tr.empty else {}
    ex_vlt = _calc_csi300_excess(res30, "2025-07-01", "2026-12-02")
    ex_full = _calc_csi300_excess(res30, "2021-01-04", "2026-12-02")
    out: dict[str, Any] = {
        "mult_1127": m_1127["mult"],
        "mult_1202": m_full["mult"],
        "full_ex3": m_full["ex3_mult"],
        "full_mdd": m_full["mdd_pct"],
        "full_calmar": m_full["calmar"],
        "full_wr": m_full["wr_pct"],
        "full_n": m_full["n"],
        "is_mult": m_is["mult"],
        "val_raw_mult": m_vr["mult"],
        "val_ex924_mult": m_vx["mult"],
        "vault_mult": m_vlt["mult"],
        "vault_ex3": m_vlt["ex3_mult"],
        "vault_mdd": m_vlt["mdd_pct"],
        "vault_wr": m_vlt["wr_pct"],
        "vault_n": m_vlt["n"],
        "vault_csi300_excess_pct": ex_vlt["excess_pct"],
        "full_csi300_excess_pct": ex_full["excess_pct"],
        "yearly": {k: v["mult"] for k, v in yrs.items()},
        "strat_counts": {str(k): int(v) for k, v in sc_cnt.items()},
    }
    if res50 is not None:
        out["mult_1202_50bps"] = w3e.slice_7metrics(res50, "2021-01-04", "2026-12-02")["mult"]
        out["vault_50bps"] = w3e.slice_7metrics(res50, "2025-07-01", "2026-12-02")["mult"]
    if res120 is not None:
        out["mult_1202_120bps"] = w3e.slice_7metrics(res120, "2021-01-04", "2026-12-02")["mult"]
        out["vault_120bps"] = w3e.slice_7metrics(res120, "2025-07-01", "2026-12-02")["mult"]
    return out


def run_showdown() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    with gzip.open(cache_dir / "w4a_slim_t2_20261202.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(cache_dir / f"w4a_full_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)

    # Precompute base & W4A scores on full 2021..2026-12-02 dfs
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig_v"] = pd.to_numeric(dfs["S1"]["sc_C_sector_leader"], errors="coerce")
    dfs["S2"]["sc_orig_v"] = pd.to_numeric(dfs["S2"]["sc_orig"], errors="coerce")
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S3"]["sc_orig_v"] = pd.to_numeric(dfs["S3"]["score"], errors="coerce")
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_t, 1.0)
    dfs["S3"]["sc_w4a_origlb"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("ORIG"), 1.0)
    dfs["S3"]["sc_w4a_w2ala"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("A"), 1.0)
    dfs["S3"]["sc_w4a_w2alb"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("B"), 1.0)
    dfs["S4"]["sc_orig_v"] = pd.to_numeric(dfs["S4"]["orig_sc"], errors="coerce")
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)

    # 1. ROUND 0 PARITY VERIFICATION
    q_m0 = {f: w2be.build_fam_queue(dfs[f], f, hub, "sc_orig_v", w2be.NATIVE_THR[f]) for f in ("S1", "S2", "S3", "S4")}
    q_m3 = {
        "S1": q_m0["S1"],
        "S2": w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", 91.0),
        "S3": q_m0["S3"],
        "S4": w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", 118.0),
    }
    q_s3_2a = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_2a", 118.0)

    thrs0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    h_fx40 = {"mode": "FIXED", "holds": {"S1": 40, "S2": 10, "S3": 10, "S4": 20}}

    a0_cl = run_strict_sim(hub, siphon, q_m0, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, h_fx40, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
    a1_cl = run_strict_sim(hub, siphon, q_m3, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, h_fx40, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
    a0_or = run_strict_sim(hub, siphon, q_m0, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, h_fx40, {"mode": "FIXED"}, yield_s4_to=("S1", "S2", "S3"), allow_same_day_swap=True)
    a1_or = run_strict_sim(hub, siphon, q_m3, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, h_fx40, {"mode": "FIXED"}, yield_s4_to=("S1", "S2", "S3"), allow_same_day_swap=True)

    p_a0_cl = w3e.slice_7metrics(a0_cl, "2021-01-04", "2026-12-02")["mult"]
    p_a1_cl = w3e.slice_7metrics(a1_cl, "2021-01-04", "2026-12-02")["mult"]
    p_a0_or = w3e.slice_7metrics(a0_or, "2021-01-04", "2026-12-02")["mult"]
    p_a1_or = w3e.slice_7metrics(a1_or, "2021-01-04", "2026-12-02")["mult"]
    print(f"=== ROUND 0 PARITY === A0_clean={p_a0_cl:.4f}x | A1_M3_clean={p_a1_cl:.4f}x | A0_orig={p_a0_or:.4f}x | A1_M3_orig={p_a1_or:.4f}x")
    assert abs(p_a0_cl - 22.2988) < 1e-3, f"A0_clean drift: {p_a0_cl}"
    assert abs(p_a1_cl - 104.9499) < 1e-3, f"A1_M3_clean drift: {p_a1_cl}"
    assert abs(p_a0_or - 38.7989) < 1e-3, f"A0_orig drift: {p_a0_or}"
    assert abs(p_a1_or - 90.8514) < 1e-3, f"A1_M3_orig drift: {p_a1_or}"

    # 2. STANDALONE ROUND 10 BLIND VAULT EVALUATION
    q_s1_wait_q12 = rs1w.build_s1_queue_with_wait(dfs["S1"], hub, slim_ctx, "sc_orig_v", 125.0, None, "Q1Q2_NOBRK", 10)
    q_s1_wait_sp = rs1w.build_s1_queue_with_wait(dfs["S1"], hub, slim_ctx, "sc_orig_v", 125.0, None, "Q1Q2_OR_SP15", 10)
    q_s3_origlb = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_w4a_origlb", 118.0)
    q_s3_w2ala = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_w4a_w2ala", 118.0)
    q_s3_w2alb = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_w4a_w2alb", 118.0)

    standalone_specs = [
        ("S1_Orig_H40", "S1", q_m0["S1"], 40, dfs["S1"]["sc_orig_v"].to_numpy()),
        ("S1_Orig_H15", "S1", q_m0["S1"], 15, dfs["S1"]["sc_orig_v"].to_numpy()),
        ("S1_Wait10_Q12_H15", "S1", q_s1_wait_q12, 15, dfs["S1"]["sc_orig_v"].to_numpy()),
        ("S1_Wait10_Q1Q2OrSp_H15", "S1", q_s1_wait_sp, 15, dfs["S1"]["sc_orig_v"].to_numpy()),
        ("S2_2B_Retained", "S2", q_m3["S2"], 10, dfs["S2"]["sc_2b"].to_numpy()),
        ("S3_Orig", "S3", q_m0["S3"], 10, dfs["S3"]["sc_orig_v"].to_numpy()),
        ("S3_W2A_Base", "S3", q_s3_2a, 10, dfs["S3"]["sc_2a"].to_numpy()),
        ("S3_W4A_OrigLB", "S3", q_s3_origlb, 10, dfs["S3"]["sc_w4a_origlb"].to_numpy()),
        ("S3_W4A_W2A_LA", "S3", q_s3_w2ala, 10, dfs["S3"]["sc_w4a_w2ala"].to_numpy()),
        ("S3_W4A_W2A_LB", "S3", q_s3_w2alb, 10, dfs["S3"]["sc_w4a_w2alb"].to_numpy()),
        ("S4_2B_Retained", "S4", q_m3["S4"], 20, dfs["S4"]["sc_2b"].to_numpy()),
    ]
    sa_out = {}
    print("\n=== ROUND 10 STANDALONE STRATEGY EVALUATION (IS / VAL_EX924 / VAULT / FULL) ===")
    for nm, fam, qq, hd, sc_arr in standalone_specs:
        h_s = {"mode": "FIXED", "holds": {"S1": hd, "S2": 10, "S3": 10, "S4": 20}}
        res = run_strict_sim(hub, siphon, {fam: qq}, tags, None, (fam,), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, h_s, {"mode": "FIXED"}, allow_same_day_swap=False)
        blk = _full_metrics_block(res)
        mono = harn.compute_6bin_monotonicity(dfs[fam], fam, sc_arr, hub, hd)
        blk["mono_sp"] = mono["spearman_bin"]
        sa_out[nm] = blk
        print(f"  {nm:24s} | Full={blk['mult_1202']:6.2f}x | IS={blk['is_mult']:5.2f}x | VALex={blk['val_ex924_mult']:5.2f}x | VAULT={blk['vault_mult']:5.2f}x ({blk['vault_n']:2d}t, wr={blk['vault_wr']:.1f}%) | sp={blk['mono_sp']:.2f}")

    # 3. DUAL-TRACK 100% SINGLE-SLOT MERGED GRAND SHOWDOWN
    merged_lineup = [
        ("A0_M0_Pure", q_m0, 40),
        ("A1_M3_Wave2B", q_m3, 40),
        ("A1b_M5_S3_2A", {"S1": q_m0["S1"], "S2": q_m3["S2"], "S3": q_s3_2a, "S4": q_m3["S4"]}, 40),
        ("W4A_Champ_WaitQ12_S3OrigLB", {"S1": q_s1_wait_q12, "S2": q_m3["S2"], "S3": q_s3_origlb, "S4": q_m3["S4"]}, 15),
        ("W4A_Alt_WaitSp_S3OrigLB", {"S1": q_s1_wait_sp, "S2": q_m3["S2"], "S3": q_s3_origlb, "S4": q_m3["S4"]}, 15),
        ("W4A_Alt_WaitSp_S3Orig", {"S1": q_s1_wait_sp, "S2": q_m3["S2"], "S3": q_m0["S3"], "S4": q_m3["S4"]}, 15),
        ("W4A_Alt_H15_S3Orig", {"S1": q_m0["S1"], "S2": q_m3["S2"], "S3": q_m0["S3"], "S4": q_m3["S4"]}, 15),
        ("W4A_Alt_H15_S3W2ALB", {"S1": q_m0["S1"], "S2": q_m3["S2"], "S3": q_s3_w2alb, "S4": q_m3["S4"]}, 15),
        ("W4A_Alt_H40_S3OrigLB", {"S1": q_m0["S1"], "S2": q_m3["S2"], "S3": q_s3_origlb, "S4": q_m3["S4"]}, 40),
        ("W4A_Alt_H40_S3W2ALA", {"S1": q_m0["S1"], "S2": q_m3["S2"], "S3": q_s3_w2ala, "S4": q_m3["S4"]}, 40),
        ("W4A_Alt_H40_S3W2ALB", {"S1": q_m0["S1"], "S2": q_m3["S2"], "S3": q_s3_w2alb, "S4": q_m3["S4"]}, 40),
    ]

    clean_out: dict[str, Any] = {}
    orig_out: dict[str, Any] = {}
    best_clean_trades: pd.DataFrame | None = None
    best_orig_trades: pd.DataFrame | None = None
    champ_clean_res: dict[str, Any] | None = None

    print("\n=== TRACK 1 PRIMARY: CLEAN NO-YIELD (ZERO SAME-DAY 09:25 YIELD, 100% SINGLE-SLOT) ===")
    for nm, qq, h1 in merged_lineup:
        hc = {"mode": "FIXED", "holds": {"S1": h1, "S2": 10, "S3": 10, "S4": 20}}
        r30 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        r50 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 50.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        r120 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 120.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        blk = _full_metrics_block(r30, r50, r120)
        clean_out[nm] = blk
        if nm == "W4A_Champ_WaitQ12_S3OrigLB":
            best_clean_trades = r30["trades"].copy()
            champ_clean_res = r30
        print(f"  {nm:28s} | 12/02={blk['mult_1202']:7.2f}x (11/27={blk['mult_1127']:6.2f}x) | IS={blk['is_mult']:5.2f}x VALex={blk['val_ex924_mult']:5.2f}x | VLT={blk['vault_mult']:5.2f}x (ex3={blk['vault_ex3']:4.2f}x, CSI+={blk['vault_csi300_excess_pct']:+6.1f}%) | MDD={blk['full_mdd']:5.1f}% Cal={blk['full_calmar']:.2f} | 50bp={blk['mult_1202_50bps']:6.2f}x 120bp={blk['mult_1202_120bps']:6.2f}x")

    print("\n=== TRACK 2 SECONDARY: ORIG YIELD_R2 (REFERENCE ONLY) ===")
    for nm, qq, h1 in merged_lineup:
        hc = {"mode": "FIXED", "holds": {"S1": h1, "S2": 10, "S3": 10, "S4": 20}}
        r30 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=("S1", "S2", "S3"), allow_same_day_swap=True)
        r50 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 50.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=("S1", "S2", "S3"), allow_same_day_swap=True)
        r120 = run_strict_sim(hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 120.0, "fusion", thrs0, hc, {"mode": "FIXED"}, yield_s4_to=("S1", "S2", "S3"), allow_same_day_swap=True)
        blk = _full_metrics_block(r30, r50, r120)
        orig_out[nm] = blk
        if nm == "W4A_Champ_WaitQ12_S3OrigLB":
            best_orig_trades = r30["trades"].copy()
        print(f"  {nm:28s} | 12/02={blk['mult_1202']:7.2f}x (11/27={blk['mult_1127']:6.2f}x) | IS={blk['is_mult']:5.2f}x VALex={blk['val_ex924_mult']:5.2f}x | VLT={blk['vault_mult']:5.2f}x | MDD={blk['full_mdd']:5.1f}% Cal={blk['full_calmar']:.2f}")

    # 4. 15-CELL NEIGHBORHOOD PLATEAU ON FULL PERIOD + VAULT (BOTH W4A S1+S3 AND ALL-4 OFF VS A1_M3)
    def _eval_merged_15(s1_wait: bool, s1_h: int, s3_layer: str | None, vary_all4: bool = False) -> dict[str, Any]:
        grid = []
        hc_g = {"mode": "FIXED", "holds": {"S1": s1_h, "S2": 10, "S3": 10, "S4": 20}}
        wms = (0.8, 1.0, 1.2) if s3_layer is not None else (1.0,)
        for wm in wms:
            if s3_layer is not None:
                s3_sc = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec(s3_layer), w_mult=wm)
            else:
                s3_sc = dfs["S3"]["sc_orig_v"].to_numpy()
            tmp3 = dfs["S3"].copy(); tmp3["sc_e"] = s3_sc
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = (
                    {"S1": 125.0 + off, "S2": 91.0 + off, "S3": 118.0 + off, "S4": 118.0 + off}
                    if vary_all4 else
                    {"S1": 125.0 + off, "S2": 91.0, "S3": 118.0 + off, "S4": 118.0}
                )
                qg = {
                    "S1": (rs1w.build_s1_queue_with_wait(dfs["S1"], hub, slim_ctx, "sc_orig_v", th_g["S1"], None, "Q1Q2_NOBRK", 10)
                           if s1_wait else w2be.build_fam_queue(dfs["S1"], "S1", hub, "sc_orig_v", th_g["S1"])),
                    "S2": w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", th_g["S2"]),
                    "S3": w2be.build_fam_queue(tmp3, "S3", hub, "sc_e", th_g["S3"]),
                    "S4": w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", th_g["S4"]),
                }
                rg = run_strict_sim(hub, siphon, qg, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", th_g, hc_g, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
                grid.append({
                    "wm": wm, "thr_off": off,
                    "full": w3e.slice_7metrics(rg, "2021-01-04", "2026-12-02")["mult"],
                    "is": w3e.slice_7metrics(rg, "2021-01-04", "2023-12-31")["mult"],
                    "val_ex": w3e.slice_7metrics(rg, "2024-01-01", "2025-06-30", exclude_924=True)["mult"],
                    "vault": w3e.slice_7metrics(rg, "2025-07-01", "2026-12-02")["mult"],
                })
        return {
            "full_min15": min(g["full"] for g in grid),
            "full_med15": round(float(np.median([g["full"] for g in grid])), 4),
            "is_min15": min(g["is"] for g in grid),
            "val_ex_min15": min(g["val_ex"] for g in grid),
            "vault_min15": min(g["vault"] for g in grid),
            "grid": grid,
        }

    n15_a1_all4 = _eval_merged_15(False, 40, None, vary_all4=True)
    n15_a1_s13 = _eval_merged_15(False, 40, None, vary_all4=False)
    n15_summary = _eval_merged_15(True, 15, "ORIG", vary_all4=True)
    n15_champ_s13 = _eval_merged_15(True, 15, "ORIG", vary_all4=False)
    n15_alt_h40 = _eval_merged_15(False, 40, "B", vary_all4=False)
    q_champ = merged_lineup[3][1]
    hc_15 = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}
    print(f"\n=== 15-CELL PLATEAU AUDIT (clean_no_yield) ===")
    print(f"  A1_M3_Wave2B    (all4)  : min={n15_a1_all4['full_min15']:.2f}x med={n15_a1_all4['full_med15']:.2f}x | is_min={n15_a1_all4['is_min15']:.2f}x val_min={n15_a1_all4['val_ex_min15']:.2f}x vlt_min={n15_a1_all4['vault_min15']:.2f}x")
    print(f"  A1_M3_Wave2B    (S1+S3) : min={n15_a1_s13['full_min15']:.2f}x med={n15_a1_s13['full_med15']:.2f}x | is_min={n15_a1_s13['is_min15']:.2f}x val_min={n15_a1_s13['val_ex_min15']:.2f}x vlt_min={n15_a1_s13['vault_min15']:.2f}x")
    print(f"  W4A_Champ       (all4)  : min={n15_summary['full_min15']:.2f}x med={n15_summary['full_med15']:.2f}x | is_min={n15_summary['is_min15']:.2f}x val_min={n15_summary['val_ex_min15']:.2f}x vlt_min={n15_summary['vault_min15']:.2f}x")
    print(f"  W4A_Champ       (S1+S3) : min={n15_champ_s13['full_min15']:.2f}x med={n15_champ_s13['full_med15']:.2f}x | is_min={n15_champ_s13['is_min15']:.2f}x val_min={n15_champ_s13['val_ex_min15']:.2f}x vlt_min={n15_champ_s13['vault_min15']:.2f}x")
    print(f"  ALT_H40_S3W2ALB (S1+S3) : min={n15_alt_h40['full_min15']:.2f}x med={n15_alt_h40['full_med15']:.2f}x | is_min={n15_alt_h40['is_min15']:.2f}x val_min={n15_alt_h40['val_ex_min15']:.2f}x vlt_min={n15_alt_h40['vault_min15']:.2f}x")

    # 5. ROUND 10 3-GATE CRITIC DYNAMIC EXIT AUDIT (ON VAULT)
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    base_full_res = run_m3_with_table2_exit(hub, siphon, q_champ, tags, slim_ctx, "2021-01-04", "2026-12-02", thrs0, hc_15["holds"], "FIXED")
    base_vlt_reset = run_m3_with_table2_exit(hub, siphon, q_champ, tags, slim_ctx, "2025-07-01", "2026-12-02", thrs0, hc_15["holds"], "FIXED")
    base_vlt_reset_m = w3e.slice_7metrics(base_vlt_reset, "2025-07-01", "2026-12-02")["mult"]

    critic_exit_out = {}
    print("\n=== ROUND 10 CRITIC 3-GATE DYNAMIC EXIT AUDIT ===")
    for em in ["S1_ADAPT_15_35", "R3_S4_HOLDMOD", "R4_GIVEBACK_BRK", "R4_STALL_Q3Q4_BRK", "R4_STRICT_DEGRADE"]:
        # Paired isolation on VAULT + FULL trades of q_champ FIXED
        bv_list, nv_list, bf_list, nf_list, v_trig = [], [], [], [], 0
        for row in base_full_res["trades"].itertuples(index=False):
            ent_t = d2i.get(str(row.entry_date), -1)
            m = t2m.get(str(row.ticker), -1)
            if ent_t < 0 or m < 0:
                continue
            bh = hc_15["holds"][str(row.strat)]
            px_in = float(ao[ent_t, m])
            if not np.isfinite(px_in) or px_in <= 0:
                continue
            ex_t_b = min(ent_t + bh, T - 1)
            while ex_t_b < T - 1 and not (hub["ht"][ex_t_b, m] and hub["sellable_open_v3"][ex_t_b, m]):
                ex_t_b += 1
            br = (float(ao[ex_t_b, m]) * (1 - c_sell)) / (px_in * (1 + c_buy)) - 1.0

            ex_t_n = ex_t_b
            pk_h = 0.0
            for td in range(ent_t, min(ent_t + max(bh + 5, 36), T - 1)):
                hd = td - ent_t + 1
                ca = float(ac[td, m]) if np.isfinite(ac[td, m]) else px_in
                ah = float(hub["ah"][td, m]) if np.isfinite(hub["ah"][td, m]) else ca
                pk_h = max(pk_h, ah / px_in - 1.0)
                st = query_daily_t2_state(slim_ctx, str(hub["dates"][td]), str(row.code)[:6])
                trig, _ = eval_exit_rule_strict(str(row.strat), hd, bh, ca / px_in - 1.0, pk_h, st, em)
                if trig:
                    tx = td + 1
                    while tx < T - 1 and not (hub["ht"][tx, m] and hub["sellable_open_v3"][tx, m]):
                        tx += 1
                    ex_t_n = tx
                    break
            nr = (float(ao[ex_t_n, m]) * (1 - c_sell)) / (px_in * (1 + c_buy)) - 1.0
            bf_list.append(br); nf_list.append(nr)
            if str(row.entry_date) >= "2025-07-01":
                bv_list.append(br); nv_list.append(nr)
                if ex_t_n != ex_t_b:
                    v_trig += 1

        p_full_r = float(np.prod(1 + np.array(nf_list)) / max(np.prod(1 + np.array(bf_list)), 1e-6))
        p_vlt_r = float(np.prod(1 + np.array(nv_list)) / max(np.prod(1 + np.array(bv_list)), 1e-6)) if bv_list else 1.0
        vlt_reset_res = run_m3_with_table2_exit(hub, siphon, q_champ, tags, slim_ctx, "2025-07-01", "2026-12-02", thrs0, hc_15["holds"], em)
        vlt_reset_m = w3e.slice_7metrics(vlt_reset_res, "2025-07-01", "2026-12-02")["mult"]
        g1 = p_full_r >= 1.10
        g2 = v_trig >= 3
        g3 = vlt_reset_m > base_vlt_reset_m
        verdict = "PASS" if (g1 and g2 and g3) else "REJECT"
        critic_exit_out[em] = {
            "paired_full_ratio": round(p_full_r, 4),
            "paired_vault_ratio": round(p_vlt_r, 4),
            "vault_triggers": v_trig,
            "vault_reset_mult": vlt_reset_m,
            "base_vault_reset_mult": base_vlt_reset_m,
            "gate1_paired_10pct": g1, "gate2_vault_trig3": g2, "gate3_vault_reset_beat": g3,
            "verdict": verdict,
        }
        print(f"  {em:20s} | PairedFull={p_full_r:.3f}x PairedVLT={p_vlt_r:.3f}x | VLT_trig={v_trig:2d} | VLT_Reset={vlt_reset_m:.3f}x vs {base_vlt_reset_m:.3f}x | {verdict}")

    # Save trade logs & showdown JSON
    if best_clean_trades is not None:
        best_clean_trades.to_csv(W4_DIR / "trades_best_clean.csv", index=False)
        best_clean_trades.to_csv(W4_DIR / "trades_best.csv", index=False)
    if best_orig_trades is not None:
        best_orig_trades.to_csv(W4_DIR / "trades_best_orig.csv", index=False)

    showdown_payload = {
        "round0_parity": {"A0_clean": p_a0_cl, "A1_M3_clean": p_a1_cl, "A0_orig": p_a0_or, "A1_M3_orig": p_a1_or},
        "standalone_r10": sa_out,
        "merged_clean_no_yield": clean_out,
        "merged_orig_yield_r2": orig_out,
        "a1_m3_all4_15cell": n15_a1_all4,
        "a1_m3_s13_15cell": n15_a1_s13,
        "champion_15cell": n15_summary,
        "champion_s13_15cell": n15_champ_s13,
        "alt_h40_s3w2alb_15cell": n15_alt_h40,
        "critic_exit_audit": critic_exit_out,
        "rss_mb": eng.rss_mb(),
    }
    with open(cache_dir / "r10_showdown_results.json", "w") as f:
        json.dump(showdown_payload, f, indent=2)

    # Save champ daily_ret <= 2024-12-31 and scores <= 2024-12-31 for truncation verify subprocess
    if champ_clean_res is not None:
        mask_tr = champ_clean_res["dates"] <= "2024-12-31"
        trunc_ref = {
            "dates": champ_clean_res["dates"][mask_tr].tolist(),
            "daily_ret": champ_clean_res["daily_ret"][mask_tr].tolist(),
            "s3_origlb_pairs": dict(zip(
                zip(dfs["S3"].loc[dfs["S3"]["date"].astype(str) <= "2024-12-31", "date"].astype(str),
                    dfs["S3"].loc[dfs["S3"]["date"].astype(str) <= "2024-12-31", "ticker"].astype(str)),
                dfs["S3"].loc[dfs["S3"]["date"].astype(str) <= "2024-12-31", "sc_w4a_origlb"].tolist(),
            )),
            "s3_w2alb_pairs": dict(zip(
                zip(dfs["S3"].loc[dfs["S3"]["date"].astype(str) <= "2024-12-31", "date"].astype(str),
                    dfs["S3"].loc[dfs["S3"]["date"].astype(str) <= "2024-12-31", "ticker"].astype(str)),
                dfs["S3"].loc[dfs["S3"]["date"].astype(str) <= "2024-12-31", "sc_w4a_w2alb"].tolist(),
            )),
        }
        with open(cache_dir / "trunc_ref_20241231.pkl", "wb") as f:
            pickle.dump(trunc_ref, f)

    print(f"[Showdown Done] Peak RSS={eng.rss_mb()} MB in {time.time()-t0:.1f}s")
    assert eng.rss_mb() < 1800.0, f"Showdown RSS > 1800 MB: {eng.rss_mb()}"


def run_trunc_prep() -> None:
    """Prepare slim <=2024-12-31 caches in isolated subprocess so verify_trunc stays < 1300 MB RSS."""
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    ctx_tr = t2b.load_table2_context("2024-12-31")
    dfs_tr = {}
    pairs_req: set[tuple[str, str]] = set()
    req_tk: set[str] = set()
    base_keep = _needed_base_cols()
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(eng.W2B_DIR / "_cache" / f"trunc_{fam.lower()}_20241231.parquet")
        keep_c = [c for c in df.columns if (c in base_keep) or ("tag" in c.lower()) or ("t2_" in c) or (not c.startswith(("d1_", "d2_", "d3_", "d4_", "d5_", "d6_", "d7_", "d8_", "d9_", "d10_", "thm_", "t1o_")))]
        keep_c = [c for c in dict.fromkeys(keep_c) if not c.startswith("fwd_")]
        df = df[keep_c].copy()
        dfs_tr[fam] = df
        pairs_req.update(zip(df["date"].astype(str).str[:10], df["ticker"].astype(str).str[:6]))
        req_tk.update(df["ticker"].astype(str).str[:6])
    slim_tr = build_slim_daily_t2_ctx(ctx_tr, keep_tickers=req_tk)
    with gzip.open(cache_dir / "w4a_trunc_slim.pkl.gz", "wb") as f:
        pickle.dump(slim_tr, f, protocol=pickle.HIGHEST_PROTOCOL)
    t1_tr = t2b.load_table1_for_candidates(pairs_req, "2024-12-31")
    for fam in ("S1", "S2", "S3", "S4"):
        out_df = t2b.attach_table2_features(dfs_tr[fam], ctx_tr, t1_df=t1_tr)
        out_df.to_parquet(cache_dir / f"w4a_trunc_{fam.lower()}.parquet", index=False)
    print(f"[trunc_prep] done in {time.time()-t0:.1f}s | RSS={eng.rss_mb()} MB")
    assert eng.rss_mb() < 1800.0


def run_verify_trunc() -> None:
    """Independent 2024-12-31 physical truncation verification (zero future contamination)."""
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    with open(cache_dir / "trunc_ref_20241231.pkl", "rb") as f:
        ref = pickle.load(f)
    with gzip.open(cache_dir / "w4a_trunc_slim.pkl.gz", "rb") as f:
        slim_tr = pickle.load(f)
    dfs_tr = {fam: pd.read_parquet(cache_dir / f"w4a_trunc_{fam.lower()}.parquet") for fam in ("S1", "S2", "S3", "S4")}
    hub_tr, siphon_tr = eng.load_w3b_hub_and_siphon("2024-12-31")

    tags_tr = eng.load_mapped_tags(hub_tr, dfs_tr)
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs_tr["S1"]["sc_orig_v"] = pd.to_numeric(dfs_tr["S1"]["sc_C_sector_leader"], errors="coerce")
    dfs_tr["S2"]["sc_2b"] = harn.score_from_terms(dfs_tr["S2"], "sc_orig", s2_t, 1.0)
    dfs_tr["S3"]["sc_w4a_origlb"] = rs3w.apply_readout(dfs_tr["S3"], rs3w.get_locked_spec("ORIG"), 1.0)
    dfs_tr["S3"]["sc_w4a_w2alb"] = rs3w.apply_readout(dfs_tr["S3"], rs3w.get_locked_spec("B"), 1.0)
    dfs_tr["S4"]["sc_2b"] = harn.score_from_terms(dfs_tr["S4"], "orig_sc", s4_t, 1.0)

    # Check exact score match vs full 2026-12-02 on dates <= 2024-12-31
    sc_diff_origlb = 0.0
    sc_diff_w2alb = 0.0
    for d_str, tk_str, v_o, v_w in zip(
        dfs_tr["S3"]["date"].astype(str), dfs_tr["S3"]["ticker"].astype(str),
        dfs_tr["S3"]["sc_w4a_origlb"], dfs_tr["S3"]["sc_w4a_w2alb"],
    ):
        sc_diff_origlb = max(sc_diff_origlb, abs(float(v_o) - float(ref["s3_origlb_pairs"][(d_str, tk_str)])))
        sc_diff_w2alb = max(sc_diff_w2alb, abs(float(v_w) - float(ref["s3_w2alb_pairs"][(d_str, tk_str)])))

    # Re-run Champion clean_no_yield strictly inside 2024-12-31 truncated hub
    q_tr = {
        "S1": rs1w.build_s1_queue_with_wait(dfs_tr["S1"], hub_tr, slim_tr, "sc_orig_v", 125.0, "2024-12-31", "Q1Q2_NOBRK", 10),
        "S2": w2be.build_fam_queue(dfs_tr["S2"], "S2", hub_tr, "sc_2b", 91.0, "2024-12-31"),
        "S3": w2be.build_fam_queue(dfs_tr["S3"], "S3", hub_tr, "sc_w4a_origlb", 118.0, "2024-12-31"),
        "S4": w2be.build_fam_queue(dfs_tr["S4"], "S4", hub_tr, "sc_2b", 118.0, "2024-12-31"),
    }
    thrs0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    hc_15 = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}
    sim_tr = run_strict_sim(hub_tr, siphon_tr, q_tr, tags_tr, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2024-12-31", 30.0, "fusion", thrs0, hc_15, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)

    assert list(sim_tr["dates"]) == ref["dates"], "Date vector mismatch on 2024-12-31 truncation!"
    ret_diff = float(np.max(np.abs(sim_tr["daily_ret"] - np.asarray(ref["daily_ret"], dtype=np.float64))))
    print(f"=== 2024-12-31 TRUNCATION CHECK === score_diff_origlb={sc_diff_origlb:.2e} | score_diff_w2alb={sc_diff_w2alb:.2e} | daily_ret_diff={ret_diff:.2e} | RSS={eng.rss_mb()} MB")
    assert sc_diff_origlb <= 1e-12 and sc_diff_w2alb <= 1e-12 and ret_diff <= 1e-12
    assert eng.rss_mb() < 1800.0
    with open(cache_dir / "trunc_verify.json", "w") as f:
        json.dump({
            "cutoff": "2024-12-31",
            "score_diff_origlb": sc_diff_origlb,
            "score_diff_w2alb": sc_diff_w2alb,
            "daily_ret_diff": ret_diff,
            "max_diff": max(sc_diff_origlb, sc_diff_w2alb, ret_diff),
            "passed": True,
            "rss_mb": eng.rss_mb(),
            "elapsed_sec": round(time.time() - t0, 2),
        }, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "prep_t2", "prep_t1", "showdown", "trunc_prep", "verify_trunc"], default="all")
    args = ap.parse_args()
    if args.stage == "prep_t2":
        run_prep_t2()
    elif args.stage == "prep_t1":
        run_prep_t1()
    elif args.stage == "showdown":
        run_showdown()
    elif args.stage == "trunc_prep":
        run_trunc_prep()
    elif args.stage == "verify_trunc":
        run_verify_trunc()
    else:
        for st in ("prep_t2", "prep_t1", "showdown", "trunc_prep", "verify_trunc"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)


if __name__ == "__main__":
    main()
