#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Gate 5 (RSS-safe <= 1450 MB): Independent raw a_daily/a_delisted verification + 2024-12-31 truncation via subprocess isolation."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

W7A_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_a_smash_and_prune")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/critic_7a_policy_amp")
sys.path.insert(0, str(W7A_DIR))

from _w7a_common import CACHE_DIR, IS_LO, SIM_DIR, VLT_HI, load_unified_hub, rss_mb
from _w7a_graft_lib import compute_base_scores, load_w7a_tags, patch_w7a_exit
import w5_sim_engine as sim_e

assert "yfinance" not in sys.modules

A_DAILY = SIM_DIR / "data/cn_hk_price_db/a_daily.parquet"
A_DELIST = SIM_DIR / "data/cn_hk_price_db/a_delisted_daily.parquet"
TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}


def load_raw_px_map(tickers_needed: set[str], dates_needed: set[str]) -> dict[tuple[str, str], dict]:
    px_map = {}
    for pq_path in (A_DAILY, A_DELIST):
        if not pq_path.exists():
            continue
        pf = pq.ParquetFile(pq_path)
        cols = pf.schema_arrow.names
        want = [c for c in ("date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "is_st", "name") if c in cols]
        for b in pf.iter_batches(batch_size=150_000, columns=want):
            df = b.to_pandas()
            df["date_s"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            m = df["date_s"].isin(dates_needed) & df["ticker"].astype(str).isin(tickers_needed)
            for r in df.loc[m].itertuples(index=False):
                cl = float(r.close) if float(r.close) > 0 else 1.0
                q_ratio = float(r.adj_close) / cl if (pd.notna(r.adj_close) and cl > 0) else 1.0
                px_map[(str(r.date_s), str(r.ticker))] = {
                    "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": cl,
                    "adj_close": float(r.adj_close), "open_adj": float(r.open) * q_ratio,
                    "volume": float(getattr(r, "volume", 1.0) or 0.0),
                    "amount": float(getattr(r, "amount", 1.0) or 0.0),
                    "is_st": getattr(r, "is_st", None), "name": getattr(r, "name", None),
                }
            del df, b
        del pf; gc.collect()
    return px_map


def run_raw_part() -> None:
    tr_p1 = pd.read_csv(OUT_DIR / "trades_base_p1.csv")
    tr_6c = pd.read_csv(OUT_DIR / "trades_ha6c_s2.csv")
    tr_6d = pd.read_csv(OUT_DIR / "trades_ha6d_s2s3.csv")
    tks = set(tr_p1["ticker"]) | set(tr_6c["ticker"]) | set(tr_6d["ticker"])
    dts = set(tr_p1["entry_date"]) | set(tr_p1["exit_date"]) | set(tr_6c["entry_date"]) | set(tr_6c["exit_date"]) | set(tr_6d["entry_date"]) | set(tr_6d["exit_date"])
    px_map = load_raw_px_map(tks, dts)

    out = {}
    for nm, tr in [("Base_P1", tr_p1), ("HA6c_850x", tr_6c), ("HA6d_3537x", tr_6d)]:
        same_day = 0
        prev_ex = -999
        mx_err = 0.0
        miss, halt, yizi_eq, st_hits = 0, 0, 0, []
        for r in tr.itertuples(index=False):
            if int(r.ent_t) <= prev_ex:
                same_day += 1
            prev_ex = int(r.ex_t)
            tk, ed, xd, ex_hh = str(r.ticker), str(r.entry_date), str(r.exit_date), int(r.exit_hhmm)
            pe, px = px_map.get((ed, tk)), px_map.get((xd, tk))
            if pe is None or px is None:
                miss += 1; continue
            mx_err = max(mx_err, abs(float(r.entry_adj_px) - pe["open_adj"]) / max(pe["open_adj"], 1e-9))
            ref = px["adj_close"] if ex_hh == 1500 else px["open_adj"]
            mx_err = max(mx_err, abs(float(r.exit_adj_px) - ref) / max(ref, 1e-9))
            if pe["volume"] <= 0 or px["volume"] <= 0:
                halt += 1
            if pe["open"] == pe["high"] == pe["low"] == pe["close"]:
                yizi_eq += 1
            if pe["is_st"] in (1, True, "1", "True"):
                st_hits.append((ed, tk))
        out[nm] = {"n_trades": int(len(tr)), "same_day_swap_violations": same_day, "missing_raw": miss, "max_rel_px_err": mx_err, "px_err_lt_1e6": mx_err < 1e-6, "halt_hits": halt, "yizi_ohcl_eq": yizi_eq, "st_hits": st_hits}
    print(json.dumps({"raw_audits": out, "rss": rss_mb()}))


def _mk_pol(dfs, hub, fam, h):
    df = dfs[fam.lower()]
    m_pol = (df["pol_amp_super_score"] >= 3.0) | (df["pol_amp_tech_match"] > 0.0)
    d2i, t2m = hub["d2i"], hub["t2m"]
    return {(fam, d2i[str(df["date"].iloc[i])[:10]], t2m[str(df["ticker"].iloc[i])]): h
            for i in np.flatnonzero(m_pol)
            if str(df["date"].iloc[i])[:10] in d2i and str(df["ticker"].iloc[i]) in t2m}


def run_full_ref() -> None:
    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_full_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)
    del dfs["w6b"]; gc.collect()
    q = {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", TH0[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")}
    r6c = sim_e.run_w5_sim(hub, siphon, q, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": _mk_pol(dfs, hub, "S2", 15)}, None, prio_order=("S1", "S3", "S2", "S4"))
    r6d = sim_e.run_w5_sim(hub, siphon, q, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": {**_mk_pol(dfs, hub, "S2", 15), **_mk_pol(dfs, hub, "S3", 15)}}, None, prio_order=("S1", "S3", "S2", "S4"))
    np.savez(OUT_DIR / "_tmp_ref_curves.npz", d6c=r6c["dates"], r6c=r6c["daily_ret"], d6d=r6d["dates"], r6d=r6d["daily_ret"])
    print(json.dumps({"rss": rss_mb()}))


def run_trunc_part() -> None:
    z = np.load(OUT_DIR / "_tmp_ref_curves.npz", allow_pickle=False)
    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2024-12-31")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_trunc_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)
    del dfs["w6b"]; gc.collect()
    q = {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", TH0[f], end_cutoff="2024-12-30") for f in ("S1", "S2", "S3", "S4")}
    r6c = sim_e.run_w5_sim(hub, siphon, q, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, "2024-12-27", 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": _mk_pol(dfs, hub, "S2", 15)}, None, prio_order=("S1", "S3", "S2", "S4"))
    r6d = sim_e.run_w5_sim(hub, siphon, q, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, "2024-12-27", 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": {**_mk_pol(dfs, hub, "S2", 15), **_mk_pol(dfs, hub, "S3", 15)}}, None, prio_order=("S1", "S3", "S2", "S4"))
    out = {}
    for nm, rt, dkey, rkey in [("HA6c", r6c, "d6c", "r6c"), ("HA6d", r6d, "d6d", "r6d")]:
        mf = (z[dkey] >= IS_LO) & (z[dkey] <= "2024-12-27")
        mt = (rt["dates"] >= IS_LO) & (rt["dates"] <= "2024-12-27")
        mx = float(np.max(np.abs(rt["daily_ret"][mt] - z[rkey][mf])))
        out[nm] = {"n_days": int(mt.sum()), "max_daily_ret_diff": mx, "pass": bool(mx == 0.0)}
    print(json.dumps({"trunc_20241231_audit": out, "rss": rss_mb()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "raw", "fullref", "trunc"])
    args = ap.parse_args()
    if args.part == "raw":
        run_raw_part()
    elif args.part == "fullref":
        run_full_ref()
    elif args.part == "trunc":
        run_trunc_part()
    else:
        p1 = json.loads(subprocess.run([sys.executable, __file__, "--part", "raw"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        p2 = json.loads(subprocess.run([sys.executable, __file__, "--part", "fullref"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        p3 = json.loads(subprocess.run([sys.executable, __file__, "--part", "trunc"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        (OUT_DIR / "_tmp_ref_curves.npz").unlink(missing_ok=True)
        res = {
            "raw_audits": p1["raw_audits"],
            "trunc_20241231_audit": p3["trunc_20241231_audit"],
            "peak_rss_mb_by_stage": {"raw": p1["rss"], "fullref": p2["rss"], "trunc": p3["rss"]},
        }
        (OUT_DIR / "audit_gate5.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print("Gate 5 RSS-safe done:", json.dumps(res["peak_rss_mb_by_stage"]), "| trunc:", res["trunc_20241231_audit"])


if __name__ == "__main__":
    main()
