#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2b_factors_part2.py
Staged ultra-low-RSS (<1.6 GB) driver for W2B Part 2 (204 factors across Domains 3 & 4):
  - Domain 3 (102, 2021+/2024+): Broker 180d cold-start icebreak x Guba(pub_time<=15:00) x 95th ind-rep crowding x Same-FY EPS
  - Domain 4 (102, 2021+): Causal KPL first-add x MAINOP product match x CNINFO IR/Notice negation-guarded x LHB x 4D W1-W4
Supports `--mode slice|cache_selected`, `--cutoff 2024-12-31`, `--stage all|store|b3|b4`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2b_common import (
    DATA_DIR,
    TMP_SLICE_DIR,
    W2B_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    stream_pit_parquet,
    within_sw_rank_pct,
)
from p2_d3_reports import build_domain3_reports
from p2_d4_concept_ir import build_domain4_concept_ir


def _build_out_idx(args, ctx: dict) -> np.ndarray | None:
    if args.mode == "slice":
        base = np.load(W2B_DIR / "s2_w2b_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        if args.cutoff:
            u_dates = u_dates[u_dates <= args.cutoff]
        return np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
    if args.t_start >= 0:
        t0_i = max(0, args.t_start)
        t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        return np.arange(t0_i, t1_i, dtype=np.int32)
    return None


def _stage_store(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    full_ev_idx = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    ge21_pos = np.flatnonzero(full_ev_idx >= i21_ev).astype(np.int32)
    idx_21_req = (full_ev_idx[ge21_pos] - i21_ev).astype(np.int32)
    ds.put_meta("M", int(len(full_ev_idx)))
    ds.put("ge21_pos", ge21_pos)
    ds.put("idx_21_req", idx_21_req)
    if len(ge21_pos) == 0:
        check_mem("W2B_P2_Store_Empty21")
        return

    s0_ev = max(0, i21_ev - 280)
    off21 = i21_ev - s0_ev
    fl = compute_trad_and_flags(ctx, need_zt=False, start_ev=s0_ev)
    trad_full21 = fl["trad_e"][off21:].copy()
    trad_21 = trad_full21[idx_21_req].copy()
    ht_21 = fl["ht_e"][off21:][idx_21_req].copy()
    listed_full21 = fl["listed_e"][off21:].copy()
    listed_21 = listed_full21[idx_21_req].copy()
    dl_21 = fl["dl_e"][off21:][idx_21_req].copy()
    is_20_21 = fl["is_20_e"][off21:][idx_21_req].astype(np.float32)
    ac_sub = fl["ac_ff"]
    ht_sub = fl["ht_all"]
    del fl
    gc.collect()

    ds.put("trad_21", trad_21)
    ds.put("ht_21", ht_21)
    ds.put("listed_full21", listed_full21)
    ds.put("listed_21", listed_21)
    ds.put("dl_21", dl_21)
    ds.put("is_20_21", is_20_21)
    del listed_full21, listed_21, dl_21, is_20_21

    ac_req = ac_sub[off21:][idx_21_req]
    for w in (5, 20, 60):
        lg = lag_mat(ac_sub, w)[off21:][idx_21_req]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where((lg > 0) & ht_21, ac_req / lg - 1.0, np.nan).astype(np.float32)
        ds.put(f"r{w}_21", rw)
        if w == 20:
            r20_21 = rw
        else:
            del rw
        del lg

    hi60_req = rolling_max(ac_sub, 60, min_p=15)[off21:][idx_21_req]
    dd60_req = (ac_req / np.maximum(hi60_req, 1e-6) - 1.0).astype(np.float32)
    ds.put("rk_dd60_21", cs_rank_pct(-dd60_req, trad_21))
    del hi60_req, dd60_req

    hi120_req = rolling_max(ac_sub, 120, min_p=30)[off21:][idx_21_req]
    dd120_req = (ac_req / np.maximum(hi120_req, 1e-6) - 1.0).astype(np.float32)
    rk_dd120 = cs_rank_pct(-dd120_req, trad_21)
    del hi120_req, dd120_req, ac_req

    lag40 = lag_mat(ac_sub, 40)
    r40_sub = np.where(lag40 > 0, ac_sub / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
    del lag40, ac_sub
    mr40_req = rolling_max(lag_mat(r40_sub, 15), 235, min_p=30)[off21:][idx_21_req]
    rk_mr40 = cs_rank_pct(mr40_req, trad_21)
    del r40_sub, mr40_req
    gc.collect()

    amt_sub = load_raw_slice(ctx, "amount", start_ev=s0_ev)
    amt_tr = np.where(ht_sub & (amt_sub > 0), amt_sub, np.nan).astype(np.float32)
    amt_req = amt_sub[off21:][idx_21_req].astype(np.float32)
    del amt_sub, ht_sub
    amt5_req = rolling_mean(amt_tr, 5, min_p=3)[off21:][idx_21_req]
    amt20_pre = lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[off21:][idx_21_req]
    del amt_tr
    spk5_21 = np.where(ht_21, amt5_req / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32)
    ds.put("spk5_21", spk5_21)
    ds.put("rk_spk5_21", cs_rank_pct(spk5_21, trad_21))
    del amt_req, amt5_req, amt20_pre, spk5_21

    req_ev = i21_ev + idx_21_req
    ds.put("fmv_21", load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=req_ev))
    ds.put("tmv_21", load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=req_ev))

    fh_d = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt"], max_stale=220, out_start_ev=i21_ev)
    rk_fund = cs_rank_pct(np.log1p(np.nan_to_num(fh_d.pop("fund_cnt")[idx_21_req], nan=0.0)), trad_21)
    del fh_d
    roe_d = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE"], max_stale=240, out_start_ev=i21_ev)
    rk_roe = cs_rank_pct(roe_d.pop("WEIGHTAVG_ROE")[idx_21_req], trad_21)
    del roe_d
    ds.put("prev_ldr_21", (0.35 * rk_mr40 + 0.30 * rk_dd120 + 0.20 * rk_fund + 0.15 * np.nan_to_num(rk_roe, nan=0.5)).astype(np.float32))
    del rk_mr40, rk_dd120, rk_fund, rk_roe

    sw1_ev, sw2_ev, _, vocab = build_sw123_pit(ctx)
    sw1_21 = sw1_ev[req_ev].copy()
    sw2_21 = sw2_ev[req_ev].copy()
    ds.put("sw1_21", sw1_21)
    ds.put("sw2_21", sw2_21)
    ds.put_meta("vocab", vocab)
    ds.put("in_sw2_r20_21", within_sw_rank_pct(r20_21, sw2_21, trad_21, vocab["unk2"], 4))
    del r20_21, sw1_21

    # Sector 60d equal-weight return aligned onto requested 2021+ rows
    p_s65 = max(0, i21_ev - 65)
    r1_sub = load_raw_slice(ctx, "ret_1d", start_ev=p_s65)
    sw2_sub = sw2_ev[p_s65:]
    K_sw = len(vocab["sw2"])
    sw2_dret = np.full((len(sw2_sub), K_sw + 1), np.nan, dtype=np.float32)
    for ti in range(len(sw2_sub)):
        mv = (sw2_sub[ti] >= 0) & (sw2_sub[ti] < K_sw) & np.isfinite(r1_sub[ti])
        if mv.any():
            si = sw2_sub[ti, mv].astype(np.int32)
            cnt_s = np.bincount(si, minlength=K_sw)
            sum_s = np.bincount(si, weights=r1_sub[ti, mv], minlength=K_sw)
            sw2_dret[ti, :K_sw] = np.where(cnt_s >= 3, sum_s / np.maximum(cnt_s, 1), np.nan)
    sw2_r60_tbl = np.full((ctx["T_ev"] - i21_ev, K_sw + 1), np.nan, dtype=np.float32)
    import pandas as pd
    sw2_r60_tbl[:, :K_sw] = pd.DataFrame(sw2_dret[:, :K_sw]).rolling(60, min_periods=20).sum().to_numpy(np.float32)[i21_ev - p_s65:]
    s2i = np.where((sw2_21 >= 0) & (sw2_21 < K_sw), sw2_21, K_sw)
    ds.put("sw2_r60_21", sw2_r60_tbl[idx_21_req[:, None], s2i])
    del r1_sub, sw2_sub, sw2_dret, sw2_r60_tbl, s2i, sw1_ev, sw2_ev, sw2_21, trad_full21, trad_21, ht_21
    gc.collect()
    check_mem("W2B_P2_Store")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", choices=("all", "store", "b3", "b4"), default="all")
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None

    if args.stage == "all":
        deps_dir = Path(args.deps_dir) if args.deps_dir else Path(tempfile.mkdtemp(prefix="_tmp_w2b_p2_", dir=str(W2B_DIR)))
        deps_dir.mkdir(parents=True, exist_ok=True)
        try:
            base_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", args.mode, "--out-dir", args.out_dir, "--deps-dir", str(deps_dir),
                "--t-start", str(args.t_start), "--t-end", str(args.t_end),
            ]
            if cutoff:
                base_cmd.extend(["--cutoff", cutoff])
            if args.keep_json:
                base_cmd.extend(["--keep-json", args.keep_json])
            keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
            need_b3 = (keep_names is None) or any(f.startswith("b3_") for f in keep_names)
            need_b4 = (keep_names is None) or any(f.startswith("b4_") for f in keep_names)

            subprocess.run([*base_cmd, "--stage", "store"], check=True)
            merged: list[dict] = []
            for st_nm, flag in [("b3", need_b3), ("b4", need_b4)]:
                if flag:
                    subprocess.run([*base_cmd, "--stage", st_nm], check=True)
                    rp = deps_dir / f"_reg_{st_nm}.json"
                    if rp.exists():
                        merged.extend(json.load(open(rp, encoding="utf-8")))
            if args.mode == "slice" and cutoff is None:
                with open(W2B_DIR / "_part2_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            print(f"[S2-W2B-Part2 DONE] {len(merged)} factors ({args.mode}, cutoff={cutoff or 'full'}) in {time.time()-t0:.1f}s", flush=True)
        finally:
            if not args.deps_dir:
                shutil.rmtree(deps_dir, ignore_errors=True)
        return

    assert args.deps_dir, "--deps-dir required"
    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _build_out_idx(args, ctx)
    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx if args.mode == "slice" else None,
        keep_names=keep_names,
        cutoff_tag=ctx["cutoff"],
        i21_ev=ctx["i21_ev"],
        t_start=max(0, args.t_start) if args.mode == "cache_selected" else 0,
    )
    with DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2) as ds:
        if args.stage == "store":
            _stage_store(ctx, ds, out_idx)
        elif args.stage == "b3":
            build_domain3_reports(ctx, collector, ds)
        elif args.stage == "b4":
            build_domain4_concept_ir(ctx, collector, ds)
        if args.stage in ("b3", "b4"):
            with open(Path(args.deps_dir) / f"_reg_{args.stage}.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
