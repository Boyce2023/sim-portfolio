#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_prep_critic_data.py — Independent PIT data preparation for Wave 5 C2d Critic.

Builds read-only temporary caches in _tmp/ for:
  - full (<= 2026-12-02)
  - trunc (<= 2024-12-31)
Zero yfinance (D12). Zero fwd_* columns. Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import os
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CRITIC_DIR = Path(__file__).resolve().parent
COEV_DIR = CRITIC_DIR.parent
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"
TMP_DIR = CRITIC_DIR / "_tmp"

for _p in (str(W4A_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table2_pit_bridge as t2b  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _collect_term_cols(terms: list[dict]) -> set[str]:
    cols: set[str] = set()
    for t in terms:
        if t.get("kind") == "inter_mul":
            cols |= _collect_term_cols([t["a"], t["b"]])
        elif "col" in t:
            cols.add(str(t["col"]))
    return cols


def _keep_base_cols() -> set[str]:
    cols = {
        "ts", "date", "ticker", "j", "name", "sw2", "pol_sc", "r1", "amt20_yi",
        "buyable_next", "gap_pct", "orig_pass_gate",
        "sc_C_sector_leader", "sc_orig", "tie_orig", "tie_sec", "score", "orig_sc",
        "stk_kpl_1d", "stk_kpl_5d", "s5a_strict", "d6_s5a_strict",
        "d3_lhasa_max_10d", "t1o_m4_mkt_yizi",
    }
    cols |= _collect_term_cols(rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"])
    cols |= _collect_term_cols(rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"])
    cols |= _collect_term_cols(rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"])
    return cols


def prep_t2(mode: str) -> None:
    t0 = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = "2026-12-02" if mode == "full" else "2024-12-31"
    ctx = t2b.load_table2_context(cutoff)
    keep_base = _keep_base_cols()
    req_tickers: set[str] = set()

    for fam in ("S1", "S2", "S3", "S4"):
        fl = fam.lower()
        if mode == "trunc":
            df = pd.read_parquet(W2B_DIR / "_cache" / f"trunc_{fl}_20241231.parquet")
        else:
            df = pd.concat([
                pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fl}_isval.parquet"),
                pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fl}_vault.parquet"),
            ], ignore_index=True)

        keep_c = [
            c for c in df.columns
            if (not c.startswith("fwd_")) and (
                (c in keep_base) or ("tag" in c.lower()) or (not c.startswith(("d1_", "d2_", "d3_", "d4_", "d5_", "d6_", "d7_", "d8_", "d9_", "d10_", "d11_", "thm_", "t1o_")))
            )
        ]
        df = df[list(dict.fromkeys(keep_c))].copy()
        for c in df.columns:
            assert not c.startswith("fwd_"), f"FWD LEAK: {c}"
        res = t2b.attach_table2_features(df, ctx, t1_df=None)
        req_tickers.update(res["ticker"].astype(str).str[:6])
        res.to_parquet(TMP_DIR / f"{mode}_{fl}.parquet", index=False)
        del df, res
        gc.collect()

    slim_ctx = build_slim_daily_t2_ctx(ctx, keep_tickers=req_tickers)
    with gzip.open(TMP_DIR / f"slim_t2_{mode}.pkl.gz", "wb") as f:
        pickle.dump(slim_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    del ctx, slim_ctx
    gc.collect()
    print(f"[prep_t2:{mode}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0


def prep_t1(mode: str) -> None:
    t0 = time.time()
    cutoff = "2026-12-02" if mode == "full" else "2024-12-31"
    pairs_req: set[tuple[str, str]] = set()
    for fam in ("s1", "s2", "s3", "s4"):
        d = pd.read_parquet(TMP_DIR / f"{mode}_{fam}.parquet", columns=["date", "ticker"])
        pairs_req.update(zip(d["date"].astype(str).str[:10], d["ticker"].astype(str).str[:6]))
    t1_df = t2b.load_table1_for_candidates(pairs_req, cutoff).drop_duplicates(["date", "code6"], keep="first")
    for fam in ("s1", "s2", "s3", "s4"):
        p = TMP_DIR / f"{mode}_{fam}.parquet"
        df = pd.read_parquet(p)
        df = df.drop(columns=[c for c in df.columns if c.startswith("t1_")], errors="ignore")
        df["_dt_k"] = df["date"].astype(str).str[:10]
        df["_c6_k"] = df["ticker"].astype(str).str[:6]
        res = df.merge(t1_df, left_on=["_dt_k", "_c6_k"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c in ("_dt_k", "_c6_k", "code6")]
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
        for c in res.columns:
            assert not c.startswith("fwd_"), f"FWD LEAK: {c}"
        res.to_parquet(p, index=False)
        del df, res
        gc.collect()
    del t1_df
    gc.collect()
    print(f"[prep_t1:{mode}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "trunc"], required=True)
    ap.add_argument("--step", choices=["all", "t2", "t1"], default="all")
    args = ap.parse_args()
    if args.step == "t2":
        prep_t2(args.mode)
    elif args.step == "t1":
        prep_t1(args.mode)
    else:
        for st in ("t2", "t1"):
            subprocess.run([sys.executable, __file__, "--mode", args.mode, "--step", st], check=True)


if __name__ == "__main__":
    main()
